/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * @addtogroup hipStreamBeginCapture hipStreamBeginCapture
 * @{
 * @ingroup GraphTest
 *
 * Device-scoped invalidation tests for stream capture.
 *
 * These tests verify that HIP's stream capture invalidation semantics match CUDA's
 * device-scoped behavior, as verified on NVIDIA hardware (RTX PRO 4000 Blackwell).
 *
 * Key principle: Invalidation is DEVICE-SCOPED, not thread-scoped or mode-scoped.
 *   - Sync APIs invalidate ALL captures on the SAME device (any thread, any mode)
 *   - Sync APIs do NOT invalidate captures on DIFFERENT devices
 *   - Capture mode (Global/ThreadLocal/Relaxed) is irrelevant for cross-thread invalidation
 *   - Legacy stream sync APIs (hipMemcpy, hipMemset, ...) invalidate a capture only if a blocking
 *     stream takes part in it: the origin or any stream that joined it through an event wait.
 *     A capture whose streams are all non-blocking is not affected.
 *   - Device-wide sync (hipDeviceSynchronize) always invalidates, blocking or not.
 */

#include <hip_test_common.hh>
#include <hip_test_kernels.hh>

#include <future>
#include <thread>

namespace {

static __global__ void addKernel(int* dst, const int* src, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

constexpr int kN = 256;

}  // anonymous namespace

// ================================================================================================
/**
 * Test: ThreadLocal capture on GPU 0, sync API from another thread on SAME GPU 0.
 *
 * Thread A: ThreadLocal capture on GPU 0
 * Thread B: hipMemcpy on GPU 0 (same device)
 *
 * Expected (per CUDA Test 10): Thread A's capture is INVALIDATED despite being ThreadLocal mode.
 * Device-scoped invalidation means same-device sync APIs invalidate ALL captures on that device.
 */
HIP_TEST_CASE(Unit_hipStreamBeginCapture_ThreadLocal_SameDevice_SyncInvalidates) {
  hipStream_t streamA = nullptr;
  int *dA = nullptr, *dB = nullptr, *hB = nullptr;
  hipGraph_t graphA = nullptr;
  hipError_t captureErrA = hipSuccess;
  hipError_t endCaptureErrA = hipSuccess;
  hipError_t syncErrB = hipSuccess;

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipStreamCreate(&streamA));
  HIP_CHECK(hipMalloc(&dA, kN * sizeof(int)));
  HIP_CHECK(hipMalloc(&dB, kN * sizeof(int)));
  hB = (int*)malloc(kN * sizeof(int));
  memset(hB, 0, kN * sizeof(int));

  std::promise<void> captureStarted, syncDone;
  auto captureReady = captureStarted.get_future();
  auto syncReady = syncDone.get_future();

  std::thread threadA([&]() {
    HIP_CHECK_THREAD(hipSetDevice(0));
    captureErrA = hipStreamBeginCapture(streamA, hipStreamCaptureModeThreadLocal);
    captureStarted.set_value();
    syncReady.wait();

    if (captureErrA == hipSuccess) {
      addKernel<<<(kN + 63) / 64, 64, 0, streamA>>>(dA, dA, kN);
      endCaptureErrA = hipStreamEndCapture(streamA, &graphA);
    }
  });

  std::thread threadB([&]() {
    HIP_CHECK_THREAD(hipSetDevice(0));  // Same device as Thread A
    captureReady.wait();

    // This sync API is on the same device as Thread A's capture.
    // Device-scoped invalidation: should invalidate Thread A's capture.
    syncErrB = hipMemcpy(dB, hB, kN * sizeof(int), hipMemcpyHostToDevice);

    syncDone.set_value();
  });

  threadA.join();
  threadB.join();
  HIP_CHECK_THREAD_FINALIZE();

  INFO("captureErrA=" << captureErrA << " endCaptureErrA=" << endCaptureErrA
                      << " syncErrB=" << syncErrB);

  // Thread B's sync should either:
  // 1. Return an error (hipErrorStreamCaptureImplicit), OR
  // 2. Succeed but invalidate Thread A's capture
  bool syncBlocked = (syncErrB != hipSuccess);
  bool captureInvalidated = (endCaptureErrA != hipSuccess);

  // At least one must be true: either sync was blocked or capture was invalidated
  REQUIRE((syncBlocked || captureInvalidated));

  // If sync succeeded, capture MUST be invalidated (device-scoped semantics)
  if (syncErrB == hipSuccess) {
    REQUIRE(endCaptureErrA != hipSuccess);
  }

  if (graphA) HIP_CHECK(hipGraphDestroy(graphA));
  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipFree(dB));
  free(hB);
  HIP_CHECK(hipStreamDestroy(streamA));
}

// ================================================================================================
/**
 * Test: Global capture on GPU 0, sync API from another thread on SAME GPU 0.
 *
 * Thread A: Global capture on GPU 0
 * Thread B: hipMemcpy on GPU 0 (same device)
 *
 * Expected (per CUDA Test 9): Thread A's capture is INVALIDATED.
 * Same-device sync APIs invalidate ALL captures, regardless of mode.
 */
HIP_TEST_CASE(Unit_hipStreamBeginCapture_Global_SameDevice_SyncInvalidates) {
  hipStream_t streamA = nullptr;
  int *dA = nullptr, *dB = nullptr, *hB = nullptr;
  hipGraph_t graphA = nullptr;
  hipError_t captureErrA = hipSuccess;
  hipError_t endCaptureErrA = hipSuccess;
  hipError_t syncErrB = hipSuccess;

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipStreamCreate(&streamA));
  HIP_CHECK(hipMalloc(&dA, kN * sizeof(int)));
  HIP_CHECK(hipMalloc(&dB, kN * sizeof(int)));
  hB = (int*)malloc(kN * sizeof(int));
  memset(hB, 0, kN * sizeof(int));

  std::promise<void> captureStarted, syncDone;
  auto captureReady = captureStarted.get_future();
  auto syncReady = syncDone.get_future();

  std::thread threadA([&]() {
    HIP_CHECK_THREAD(hipSetDevice(0));
    captureErrA = hipStreamBeginCapture(streamA, hipStreamCaptureModeGlobal);
    captureStarted.set_value();
    syncReady.wait();

    if (captureErrA == hipSuccess) {
      addKernel<<<(kN + 63) / 64, 64, 0, streamA>>>(dA, dA, kN);
      endCaptureErrA = hipStreamEndCapture(streamA, &graphA);
    }
  });

  std::thread threadB([&]() {
    HIP_CHECK_THREAD(hipSetDevice(0));  // Same device as Thread A
    captureReady.wait();

    syncErrB = hipMemcpy(dB, hB, kN * sizeof(int), hipMemcpyHostToDevice);

    syncDone.set_value();
  });

  threadA.join();
  threadB.join();
  HIP_CHECK_THREAD_FINALIZE();

  INFO("captureErrA=" << captureErrA << " endCaptureErrA=" << endCaptureErrA
                      << " syncErrB=" << syncErrB);

  bool syncBlocked = (syncErrB != hipSuccess);
  bool captureInvalidated = (endCaptureErrA != hipSuccess);

  REQUIRE((syncBlocked || captureInvalidated));

  if (syncErrB == hipSuccess) {
    REQUIRE(endCaptureErrA != hipSuccess);
  }

  if (graphA) HIP_CHECK(hipGraphDestroy(graphA));
  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipFree(dB));
  free(hB);
  HIP_CHECK(hipStreamDestroy(streamA));
}

// ================================================================================================
/**
 * Test: Relaxed capture on GPU 0, sync API from another thread on SAME GPU 0.
 *
 * Thread A: Relaxed capture on GPU 0
 * Thread B: hipMemcpy on GPU 0 (same device)
 *
 * Expected: Thread A's capture is INVALIDATED.
 * Relaxed mode doesn't exempt from device-scoped invalidation.
 */
HIP_TEST_CASE(Unit_hipStreamBeginCapture_Relaxed_SameDevice_SyncInvalidates) {
  hipStream_t streamA = nullptr;
  int *dA = nullptr, *dB = nullptr, *hB = nullptr;
  hipGraph_t graphA = nullptr;
  hipError_t captureErrA = hipSuccess;
  hipError_t endCaptureErrA = hipSuccess;
  hipError_t syncErrB = hipSuccess;

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipStreamCreate(&streamA));
  HIP_CHECK(hipMalloc(&dA, kN * sizeof(int)));
  HIP_CHECK(hipMalloc(&dB, kN * sizeof(int)));
  hB = (int*)malloc(kN * sizeof(int));
  memset(hB, 0, kN * sizeof(int));

  std::promise<void> captureStarted, syncDone;
  auto captureReady = captureStarted.get_future();
  auto syncReady = syncDone.get_future();

  std::thread threadA([&]() {
    HIP_CHECK_THREAD(hipSetDevice(0));
    captureErrA = hipStreamBeginCapture(streamA, hipStreamCaptureModeRelaxed);
    captureStarted.set_value();
    syncReady.wait();

    if (captureErrA == hipSuccess) {
      addKernel<<<(kN + 63) / 64, 64, 0, streamA>>>(dA, dA, kN);
      endCaptureErrA = hipStreamEndCapture(streamA, &graphA);
    }
  });

  std::thread threadB([&]() {
    HIP_CHECK_THREAD(hipSetDevice(0));  // Same device
    captureReady.wait();

    syncErrB = hipMemcpy(dB, hB, kN * sizeof(int), hipMemcpyHostToDevice);

    syncDone.set_value();
  });

  threadA.join();
  threadB.join();
  HIP_CHECK_THREAD_FINALIZE();

  INFO("captureErrA=" << captureErrA << " endCaptureErrA=" << endCaptureErrA
                      << " syncErrB=" << syncErrB);

  bool syncBlocked = (syncErrB != hipSuccess);
  bool captureInvalidated = (endCaptureErrA != hipSuccess);

  REQUIRE((syncBlocked || captureInvalidated));

  if (syncErrB == hipSuccess) {
    REQUIRE(endCaptureErrA != hipSuccess);
  }

  if (graphA) HIP_CHECK(hipGraphDestroy(graphA));
  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipFree(dB));
  free(hB);
  HIP_CHECK(hipStreamDestroy(streamA));
}

// ================================================================================================
/**
 * Test: Global capture on GPU 0, sync API from another thread on DIFFERENT GPU 1.
 *
 * Thread A: Global capture on GPU 0
 * Thread B: hipMemcpy on GPU 1 (different device)
 *
 * Expected (per CUDA Tests 2-4): Thread A's capture is NOT invalidated.
 * Different-device sync APIs do not trigger cross-device invalidation.
 */
HIP_TEST_CASE(Unit_hipStreamBeginCapture_Global_DifferentDevice_SyncDoesNotInvalidate) {
  const int deviceCount = HipTest::getDeviceCount();
  if (deviceCount < 2) {
    HIP_SKIP_TEST(
        "Global_DifferentDevice_SyncDoesNotInvalidate requires at least 2 GPUs — skipping.");
    return;
  }

  hipStream_t streamA = nullptr;
  int *dA = nullptr, *dB = nullptr, *hB = nullptr;
  hipGraph_t graphA = nullptr;
  hipError_t captureErrA = hipSuccess;
  hipError_t endCaptureErrA = hipSuccess;
  hipError_t syncErrB = hipSuccess;

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipStreamCreate(&streamA));
  HIP_CHECK(hipMalloc(&dA, kN * sizeof(int)));

  HIP_CHECK(hipSetDevice(1));
  HIP_CHECK(hipMalloc(&dB, kN * sizeof(int)));
  hB = (int*)malloc(kN * sizeof(int));
  memset(hB, 0, kN * sizeof(int));

  std::promise<void> captureStarted, syncDone;
  auto captureReady = captureStarted.get_future();
  auto syncReady = syncDone.get_future();

  std::thread threadA([&]() {
    HIP_CHECK_THREAD(hipSetDevice(0));
    captureErrA = hipStreamBeginCapture(streamA, hipStreamCaptureModeGlobal);
    captureStarted.set_value();
    syncReady.wait();

    if (captureErrA == hipSuccess) {
      addKernel<<<(kN + 63) / 64, 64, 0, streamA>>>(dA, dA, kN);
      endCaptureErrA = hipStreamEndCapture(streamA, &graphA);
    }
  });

  std::thread threadB([&]() {
    HIP_CHECK_THREAD(hipSetDevice(1));  // DIFFERENT device from Thread A
    captureReady.wait();

    // This sync API is on a different device.
    // Should NOT invalidate Thread A's capture (device-scoped).
    syncErrB = hipMemcpy(dB, hB, kN * sizeof(int), hipMemcpyHostToDevice);

    syncDone.set_value();
  });

  threadA.join();
  threadB.join();
  HIP_CHECK_THREAD_FINALIZE();

  INFO("captureErrA=" << captureErrA << " endCaptureErrA=" << endCaptureErrA
                      << " syncErrB=" << syncErrB);

  // Thread B's sync should succeed (different device)
  REQUIRE(syncErrB == hipSuccess);

  // Thread A's capture should NOT be invalidated (different device)
  REQUIRE(captureErrA == hipSuccess);
  REQUIRE(endCaptureErrA == hipSuccess);
  REQUIRE(graphA != nullptr);

  HIP_CHECK(hipSetDevice(0));
  if (graphA) HIP_CHECK(hipGraphDestroy(graphA));
  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipStreamDestroy(streamA));

  HIP_CHECK(hipSetDevice(1));
  HIP_CHECK(hipFree(dB));
  free(hB);
}

// ================================================================================================
/**
 * Test: ThreadLocal capture on GPU 0, sync API from another thread on DIFFERENT GPU 1.
 *
 * Thread A: ThreadLocal capture on GPU 0
 * Thread B: hipMemcpy on GPU 1 (different device)
 *
 * Expected (per CUDA Test 1): Thread A's capture is NOT invalidated.
 * This is the original ROCM-1945 scenario that was fixed.
 */
HIP_TEST_CASE(Unit_hipStreamBeginCapture_ThreadLocal_DifferentDevice_SyncDoesNotInvalidate) {
  const int deviceCount = HipTest::getDeviceCount();
  if (deviceCount < 2) {
    HIP_SKIP_TEST(
        "ThreadLocal_DifferentDevice_SyncDoesNotInvalidate requires at least 2 GPUs — skipping.");
    return;
  }

  hipStream_t streamA = nullptr;
  int *dA = nullptr, *dB = nullptr, *hB = nullptr;
  hipGraph_t graphA = nullptr;
  hipError_t captureErrA = hipSuccess;
  hipError_t endCaptureErrA = hipSuccess;
  hipError_t syncErrB = hipSuccess;

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipStreamCreate(&streamA));
  HIP_CHECK(hipMalloc(&dA, kN * sizeof(int)));

  HIP_CHECK(hipSetDevice(1));
  HIP_CHECK(hipMalloc(&dB, kN * sizeof(int)));
  hB = (int*)malloc(kN * sizeof(int));
  memset(hB, 0, kN * sizeof(int));

  std::promise<void> captureStarted, syncDone;
  auto captureReady = captureStarted.get_future();
  auto syncReady = syncDone.get_future();

  std::thread threadA([&]() {
    HIP_CHECK_THREAD(hipSetDevice(0));
    captureErrA = hipStreamBeginCapture(streamA, hipStreamCaptureModeThreadLocal);
    captureStarted.set_value();
    syncReady.wait();

    if (captureErrA == hipSuccess) {
      addKernel<<<(kN + 63) / 64, 64, 0, streamA>>>(dA, dA, kN);
      endCaptureErrA = hipStreamEndCapture(streamA, &graphA);
    }
  });

  std::thread threadB([&]() {
    HIP_CHECK_THREAD(hipSetDevice(1));  // DIFFERENT device
    captureReady.wait();

    syncErrB = hipMemcpy(dB, hB, kN * sizeof(int), hipMemcpyHostToDevice);

    syncDone.set_value();
  });

  threadA.join();
  threadB.join();
  HIP_CHECK_THREAD_FINALIZE();

  INFO("captureErrA=" << captureErrA << " endCaptureErrA=" << endCaptureErrA
                      << " syncErrB=" << syncErrB);

  REQUIRE(syncErrB == hipSuccess);
  REQUIRE(captureErrA == hipSuccess);
  REQUIRE(endCaptureErrA == hipSuccess);
  REQUIRE(graphA != nullptr);

  HIP_CHECK(hipSetDevice(0));
  if (graphA) HIP_CHECK(hipGraphDestroy(graphA));
  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipStreamDestroy(streamA));

  HIP_CHECK(hipSetDevice(1));
  HIP_CHECK(hipFree(dB));
  free(hB);
}

// ================================================================================================
/**
 * Test: Relaxed capture on GPU 0, sync API from another thread on DIFFERENT GPU 1.
 *
 * Thread A: Relaxed capture on GPU 0
 * Thread B: hipMemcpy on GPU 1 (different device)
 *
 * Expected (per CUDA Test 5): Thread A's capture is NOT invalidated.
 */
HIP_TEST_CASE(Unit_hipStreamBeginCapture_Relaxed_DifferentDevice_SyncDoesNotInvalidate) {
  const int deviceCount = HipTest::getDeviceCount();
  if (deviceCount < 2) {
    HIP_SKIP_TEST(
        "Relaxed_DifferentDevice_SyncDoesNotInvalidate requires at least 2 GPUs — skipping.");
    return;
  }

  hipStream_t streamA = nullptr;
  int *dA = nullptr, *dB = nullptr, *hB = nullptr;
  hipGraph_t graphA = nullptr;
  hipError_t captureErrA = hipSuccess;
  hipError_t endCaptureErrA = hipSuccess;
  hipError_t syncErrB = hipSuccess;

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipStreamCreate(&streamA));
  HIP_CHECK(hipMalloc(&dA, kN * sizeof(int)));

  HIP_CHECK(hipSetDevice(1));
  HIP_CHECK(hipMalloc(&dB, kN * sizeof(int)));
  hB = (int*)malloc(kN * sizeof(int));
  memset(hB, 0, kN * sizeof(int));

  std::promise<void> captureStarted, syncDone;
  auto captureReady = captureStarted.get_future();
  auto syncReady = syncDone.get_future();

  std::thread threadA([&]() {
    HIP_CHECK_THREAD(hipSetDevice(0));
    captureErrA = hipStreamBeginCapture(streamA, hipStreamCaptureModeRelaxed);
    captureStarted.set_value();
    syncReady.wait();

    if (captureErrA == hipSuccess) {
      addKernel<<<(kN + 63) / 64, 64, 0, streamA>>>(dA, dA, kN);
      endCaptureErrA = hipStreamEndCapture(streamA, &graphA);
    }
  });

  std::thread threadB([&]() {
    HIP_CHECK_THREAD(hipSetDevice(1));  // DIFFERENT device
    captureReady.wait();

    syncErrB = hipMemcpy(dB, hB, kN * sizeof(int), hipMemcpyHostToDevice);

    syncDone.set_value();
  });

  threadA.join();
  threadB.join();
  HIP_CHECK_THREAD_FINALIZE();

  INFO("captureErrA=" << captureErrA << " endCaptureErrA=" << endCaptureErrA
                      << " syncErrB=" << syncErrB);

  REQUIRE(syncErrB == hipSuccess);
  REQUIRE(captureErrA == hipSuccess);
  REQUIRE(endCaptureErrA == hipSuccess);
  REQUIRE(graphA != nullptr);

  HIP_CHECK(hipSetDevice(0));
  if (graphA) HIP_CHECK(hipGraphDestroy(graphA));
  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipStreamDestroy(streamA));

  HIP_CHECK(hipSetDevice(1));
  HIP_CHECK(hipFree(dB));
  free(hB);
}

// ================================================================================================
/**
 * Test: ThreadLocal capture on GPU 0, graphLaunch from another thread on GPU 1.
 *
 * Thread A: ThreadLocal capture on GPU 0, holds it open
 * Thread B: ThreadLocal capture on GPU 1, ends it, instantiates, then calls hipGraphLaunch
 *
 * Expected: Thread A's capture survives Thread B's graph launch (different device).
 *
 * This is the original ROCM-1945 regression scenario: hipGraphLaunch internally
 * triggers CHECK_STREAM_CAPTURING() on the null stream. Device-scoped invalidation
 * means it should only affect captures on the same device.
 */
HIP_TEST_CASE(Unit_hipStreamBeginCapture_ThreadLocal_GraphLaunch_DifferentDevice) {
  const int deviceCount = HipTest::getDeviceCount();
  if (deviceCount < 2) {
    HIP_SKIP_TEST(
        "ThreadLocal_GraphLaunch_DifferentDevice requires at least 2 GPUs — skipping.");
    return;
  }

  hipStream_t streamA = nullptr, streamB = nullptr;
  int* dA = nullptr;
  int* dB_src = nullptr;
  int* dB_dst = nullptr;
  hipGraph_t graphA = nullptr, graphB = nullptr;
  hipGraphExec_t execB = nullptr;
  hipError_t captureErrA = hipSuccess;
  hipError_t captureErrB = hipSuccess;
  hipError_t launchErrB = hipSuccess;

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipStreamCreate(&streamA));
  HIP_CHECK(hipMalloc(&dA, kN * sizeof(int)));

  HIP_CHECK(hipSetDevice(1));
  HIP_CHECK(hipStreamCreate(&streamB));
  HIP_CHECK(hipMalloc(&dB_src, kN * sizeof(int)));
  HIP_CHECK(hipMalloc(&dB_dst, kN * sizeof(int)));
  HIP_CHECK(hipMemset(dB_src, 1, kN * sizeof(int)));
  HIP_CHECK(hipMemset(dB_dst, 0, kN * sizeof(int)));

  std::promise<void> captureStarted, launchDone;
  auto captureReady = captureStarted.get_future();
  auto launchReady = launchDone.get_future();

  std::thread threadA([&]() {
    HIP_CHECK_THREAD(hipSetDevice(0));
    captureErrA = hipStreamBeginCapture(streamA, hipStreamCaptureModeThreadLocal);

    captureStarted.set_value();  // signal B: A's capture is active
    launchReady.wait();          // wait for B: graph launch done

    if (captureErrA == hipSuccess) {
      addKernel<<<(kN + 63) / 64, 64, 0, streamA>>>(dA, dA, kN);
      captureErrA = hipStreamEndCapture(streamA, &graphA);
    }
  });

  std::thread threadB([&]() {
    HIP_CHECK_THREAD(hipSetDevice(1));
    captureReady.wait();  // wait for A's capture to start

    captureErrB = hipStreamBeginCapture(streamB, hipStreamCaptureModeThreadLocal);
    if (captureErrB == hipSuccess) {
      addKernel<<<(kN + 63) / 64, 64, 0, streamB>>>(dB_dst, dB_src, kN);
      captureErrB = hipStreamEndCapture(streamB, &graphB);
    }
    if (captureErrB == hipSuccess) {
      captureErrB = hipGraphInstantiate(&execB, graphB, nullptr, nullptr, 0);
    }
    if (captureErrB == hipSuccess) {
      // This hipGraphLaunch internally triggers CHECK_STREAM_CAPTURING on the null stream.
      // Device-scoped: it must NOT invalidate Thread A's capture (different device).
      launchErrB = hipGraphLaunch(execB, streamB);
      HIP_CHECK_THREAD(hipStreamSynchronize(streamB));
    }

    launchDone.set_value();  // signal A: graph launch complete
  });

  threadA.join();
  threadB.join();
  HIP_CHECK_THREAD_FINALIZE();

  INFO("captureErrA=" << captureErrA << " captureErrB=" << captureErrB
                      << " launchErrB=" << launchErrB);
  REQUIRE(captureErrB == hipSuccess);
  REQUIRE(launchErrB == hipSuccess);
  REQUIRE(captureErrA == hipSuccess);

  HIP_CHECK(hipSetDevice(0));
  if (graphA) HIP_CHECK(hipGraphDestroy(graphA));
  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipStreamDestroy(streamA));

  HIP_CHECK(hipSetDevice(1));
  if (execB) HIP_CHECK(hipGraphExecDestroy(execB));
  if (graphB) HIP_CHECK(hipGraphDestroy(graphB));
  HIP_CHECK(hipFree(dB_src));
  HIP_CHECK(hipFree(dB_dst));
  HIP_CHECK(hipStreamDestroy(streamB));
}

// ================================================================================================
// Non-blocking stream capture tests (SWDEV-612450).
//
// Legacy stream sync APIs (hipMemset, hipMemcpy without stream arg) have no implicit
// dependency on non-blocking streams. CUDA does NOT invalidate non-blocking captures
// for these APIs. The following 6 tests cover all 3 capture modes x 2 thread scenarios.
// ================================================================================================

/**
 * Test: ThreadLocal capture on a non-blocking stream, sync API from another thread on same device.
 *
 * Thread A: ThreadLocal capture on non-blocking stream, GPU 0
 * Thread B: hipMemcpy on GPU 0 (same device, legacy stream)
 *
 * Expected (per CUDA): Thread A's capture is NOT invalidated.
 * Non-blocking streams have no implicit dependency on the legacy stream.
 */
HIP_TEST_CASE(Unit_hipStreamBeginCapture_NonBlocking_ThreadLocal_SameDevice_SyncDoesNotInvalidate) {
  hipStream_t streamA = nullptr;
  int *dA = nullptr, *dB = nullptr, *hB = nullptr;
  hipGraph_t graphA = nullptr;
  hipError_t captureErrA = hipSuccess;
  hipError_t endCaptureErrA = hipSuccess;
  hipError_t syncErrB = hipSuccess;

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipStreamCreateWithFlags(&streamA, hipStreamNonBlocking));
  HIP_CHECK(hipMalloc(&dA, kN * sizeof(int)));
  HIP_CHECK(hipMalloc(&dB, kN * sizeof(int)));
  hB = (int*)malloc(kN * sizeof(int));
  memset(hB, 0, kN * sizeof(int));

  std::promise<void> captureStarted, syncDone;
  auto captureReady = captureStarted.get_future();
  auto syncReady = syncDone.get_future();

  std::thread threadA([&]() {
    HIP_CHECK_THREAD(hipSetDevice(0));
    captureErrA = hipStreamBeginCapture(streamA, hipStreamCaptureModeThreadLocal);
    captureStarted.set_value();
    syncReady.wait();

    if (captureErrA == hipSuccess) {
      addKernel<<<(kN + 63) / 64, 64, 0, streamA>>>(dA, dA, kN);
      endCaptureErrA = hipStreamEndCapture(streamA, &graphA);
    }
  });

  std::thread threadB([&]() {
    HIP_CHECK_THREAD(hipSetDevice(0));  // Same device
    captureReady.wait();

    // Legacy stream sync — should NOT invalidate non-blocking capture
    syncErrB = hipMemcpy(dB, hB, kN * sizeof(int), hipMemcpyHostToDevice);

    syncDone.set_value();
  });

  threadA.join();
  threadB.join();
  HIP_CHECK_THREAD_FINALIZE();

  INFO("captureErrA=" << captureErrA << " endCaptureErrA=" << endCaptureErrA
                      << " syncErrB=" << syncErrB);

  REQUIRE(syncErrB == hipSuccess);
  REQUIRE(captureErrA == hipSuccess);
  REQUIRE(endCaptureErrA == hipSuccess);
  REQUIRE(graphA != nullptr);

  if (graphA) HIP_CHECK(hipGraphDestroy(graphA));
  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipFree(dB));
  free(hB);
  HIP_CHECK(hipStreamDestroy(streamA));
}

// ================================================================================================
/**
 * Test: Global capture on a non-blocking stream, sync API from another thread on same device.
 *
 * Thread A: Global capture on non-blocking stream, GPU 0
 * Thread B: hipMemcpy on GPU 0 (same device, legacy stream)
 *
 * Expected (per CUDA): Thread A's capture is NOT invalidated.
 */
HIP_TEST_CASE(Unit_hipStreamBeginCapture_NonBlocking_Global_SameDevice_SyncDoesNotInvalidate) {
  hipStream_t streamA = nullptr;
  int *dA = nullptr, *dB = nullptr, *hB = nullptr;
  hipGraph_t graphA = nullptr;
  hipError_t captureErrA = hipSuccess;
  hipError_t endCaptureErrA = hipSuccess;
  hipError_t syncErrB = hipSuccess;

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipStreamCreateWithFlags(&streamA, hipStreamNonBlocking));
  HIP_CHECK(hipMalloc(&dA, kN * sizeof(int)));
  HIP_CHECK(hipMalloc(&dB, kN * sizeof(int)));
  hB = (int*)malloc(kN * sizeof(int));
  memset(hB, 0, kN * sizeof(int));

  std::promise<void> captureStarted, syncDone;
  auto captureReady = captureStarted.get_future();
  auto syncReady = syncDone.get_future();

  std::thread threadA([&]() {
    HIP_CHECK_THREAD(hipSetDevice(0));
    captureErrA = hipStreamBeginCapture(streamA, hipStreamCaptureModeGlobal);
    captureStarted.set_value();
    syncReady.wait();

    if (captureErrA == hipSuccess) {
      addKernel<<<(kN + 63) / 64, 64, 0, streamA>>>(dA, dA, kN);
      endCaptureErrA = hipStreamEndCapture(streamA, &graphA);
    }
  });

  std::thread threadB([&]() {
    HIP_CHECK_THREAD(hipSetDevice(0));  // Same device
    captureReady.wait();

    syncErrB = hipMemcpy(dB, hB, kN * sizeof(int), hipMemcpyHostToDevice);

    syncDone.set_value();
  });

  threadA.join();
  threadB.join();
  HIP_CHECK_THREAD_FINALIZE();

  INFO("captureErrA=" << captureErrA << " endCaptureErrA=" << endCaptureErrA
                      << " syncErrB=" << syncErrB);

  REQUIRE(syncErrB == hipSuccess);
  REQUIRE(captureErrA == hipSuccess);
  REQUIRE(endCaptureErrA == hipSuccess);
  REQUIRE(graphA != nullptr);

  if (graphA) HIP_CHECK(hipGraphDestroy(graphA));
  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipFree(dB));
  free(hB);
  HIP_CHECK(hipStreamDestroy(streamA));
}

// ================================================================================================
/**
 * Test: Relaxed capture on a non-blocking stream, sync API from another thread on same device.
 *
 * Thread A: Relaxed capture on non-blocking stream, GPU 0
 * Thread B: hipMemcpy on GPU 0 (same device, legacy stream)
 *
 * Expected (per CUDA): Thread A's capture is NOT invalidated.
 */
HIP_TEST_CASE(Unit_hipStreamBeginCapture_NonBlocking_Relaxed_SameDevice_SyncDoesNotInvalidate) {
  hipStream_t streamA = nullptr;
  int *dA = nullptr, *dB = nullptr, *hB = nullptr;
  hipGraph_t graphA = nullptr;
  hipError_t captureErrA = hipSuccess;
  hipError_t endCaptureErrA = hipSuccess;
  hipError_t syncErrB = hipSuccess;

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipStreamCreateWithFlags(&streamA, hipStreamNonBlocking));
  HIP_CHECK(hipMalloc(&dA, kN * sizeof(int)));
  HIP_CHECK(hipMalloc(&dB, kN * sizeof(int)));
  hB = (int*)malloc(kN * sizeof(int));
  memset(hB, 0, kN * sizeof(int));

  std::promise<void> captureStarted, syncDone;
  auto captureReady = captureStarted.get_future();
  auto syncReady = syncDone.get_future();

  std::thread threadA([&]() {
    HIP_CHECK_THREAD(hipSetDevice(0));
    captureErrA = hipStreamBeginCapture(streamA, hipStreamCaptureModeRelaxed);
    captureStarted.set_value();
    syncReady.wait();

    if (captureErrA == hipSuccess) {
      addKernel<<<(kN + 63) / 64, 64, 0, streamA>>>(dA, dA, kN);
      endCaptureErrA = hipStreamEndCapture(streamA, &graphA);
    }
  });

  std::thread threadB([&]() {
    HIP_CHECK_THREAD(hipSetDevice(0));  // Same device
    captureReady.wait();

    syncErrB = hipMemcpy(dB, hB, kN * sizeof(int), hipMemcpyHostToDevice);

    syncDone.set_value();
  });

  threadA.join();
  threadB.join();
  HIP_CHECK_THREAD_FINALIZE();

  INFO("captureErrA=" << captureErrA << " endCaptureErrA=" << endCaptureErrA
                      << " syncErrB=" << syncErrB);

  REQUIRE(syncErrB == hipSuccess);
  REQUIRE(captureErrA == hipSuccess);
  REQUIRE(endCaptureErrA == hipSuccess);
  REQUIRE(graphA != nullptr);

  if (graphA) HIP_CHECK(hipGraphDestroy(graphA));
  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipFree(dB));
  free(hB);
  HIP_CHECK(hipStreamDestroy(streamA));
}

// ================================================================================================
/**
 * Test: ThreadLocal capture on a non-blocking stream, sync API from SAME thread.
 *
 * Single thread: ThreadLocal capture on non-blocking stream, then hipMemcpy on same device.
 *
 * Expected (per CUDA): Capture is NOT invalidated.
 * Non-blocking streams have no legacy stream dependency even within the same thread.
 */
HIP_TEST_CASE(Unit_hipStreamBeginCapture_NonBlocking_ThreadLocal_SameThread_SyncDoesNotInvalidate) {
  hipStream_t streamA = nullptr;
  int *dA = nullptr, *dB = nullptr, *hB = nullptr;
  hipGraph_t graphA = nullptr;

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipStreamCreateWithFlags(&streamA, hipStreamNonBlocking));
  HIP_CHECK(hipMalloc(&dA, kN * sizeof(int)));
  HIP_CHECK(hipMalloc(&dB, kN * sizeof(int)));
  hB = (int*)malloc(kN * sizeof(int));
  memset(hB, 0, kN * sizeof(int));

  HIP_CHECK(hipStreamBeginCapture(streamA, hipStreamCaptureModeThreadLocal));

  // Legacy stream sync on same thread — should NOT invalidate non-blocking capture
  HIP_CHECK(hipMemcpy(dB, hB, kN * sizeof(int), hipMemcpyHostToDevice));

  addKernel<<<(kN + 63) / 64, 64, 0, streamA>>>(dA, dA, kN);
  HIP_CHECK(hipStreamEndCapture(streamA, &graphA));

  REQUIRE(graphA != nullptr);

  HIP_CHECK(hipGraphDestroy(graphA));
  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipFree(dB));
  free(hB);
  HIP_CHECK(hipStreamDestroy(streamA));
}

// ================================================================================================
/**
 * Test: Global capture on a non-blocking stream, sync API from SAME thread.
 *
 * Single thread: Global capture on non-blocking stream, then hipMemcpy on same device.
 *
 * Expected (per CUDA): Capture is NOT invalidated.
 */
HIP_TEST_CASE(Unit_hipStreamBeginCapture_NonBlocking_Global_SameThread_SyncDoesNotInvalidate) {
  hipStream_t streamA = nullptr;
  int *dA = nullptr, *dB = nullptr, *hB = nullptr;
  hipGraph_t graphA = nullptr;

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipStreamCreateWithFlags(&streamA, hipStreamNonBlocking));
  HIP_CHECK(hipMalloc(&dA, kN * sizeof(int)));
  HIP_CHECK(hipMalloc(&dB, kN * sizeof(int)));
  hB = (int*)malloc(kN * sizeof(int));
  memset(hB, 0, kN * sizeof(int));

  HIP_CHECK(hipStreamBeginCapture(streamA, hipStreamCaptureModeGlobal));

  // Legacy stream sync on same thread — should NOT invalidate non-blocking capture
  HIP_CHECK(hipMemcpy(dB, hB, kN * sizeof(int), hipMemcpyHostToDevice));

  addKernel<<<(kN + 63) / 64, 64, 0, streamA>>>(dA, dA, kN);
  HIP_CHECK(hipStreamEndCapture(streamA, &graphA));

  REQUIRE(graphA != nullptr);

  HIP_CHECK(hipGraphDestroy(graphA));
  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipFree(dB));
  free(hB);
  HIP_CHECK(hipStreamDestroy(streamA));
}

// ================================================================================================
/**
 * Test: Relaxed capture on a non-blocking stream, sync API from SAME thread.
 *
 * Single thread: Relaxed capture on non-blocking stream, then hipMemcpy on same device.
 *
 * Expected (per CUDA): Capture is NOT invalidated.
 */
HIP_TEST_CASE(Unit_hipStreamBeginCapture_NonBlocking_Relaxed_SameThread_SyncDoesNotInvalidate) {
  hipStream_t streamA = nullptr;
  int *dA = nullptr, *dB = nullptr, *hB = nullptr;
  hipGraph_t graphA = nullptr;

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipStreamCreateWithFlags(&streamA, hipStreamNonBlocking));
  HIP_CHECK(hipMalloc(&dA, kN * sizeof(int)));
  HIP_CHECK(hipMalloc(&dB, kN * sizeof(int)));
  hB = (int*)malloc(kN * sizeof(int));
  memset(hB, 0, kN * sizeof(int));

  HIP_CHECK(hipStreamBeginCapture(streamA, hipStreamCaptureModeRelaxed));

  // Legacy stream sync on same thread — should NOT invalidate non-blocking capture
  HIP_CHECK(hipMemcpy(dB, hB, kN * sizeof(int), hipMemcpyHostToDevice));

  addKernel<<<(kN + 63) / 64, 64, 0, streamA>>>(dA, dA, kN);
  HIP_CHECK(hipStreamEndCapture(streamA, &graphA));

  REQUIRE(graphA != nullptr);

  HIP_CHECK(hipGraphDestroy(graphA));
  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipFree(dB));
  free(hB);
  HIP_CHECK(hipStreamDestroy(streamA));
}

// ================================================================================================
namespace {

constexpr int kLegacyMemcpy = 0;
constexpr int kLegacyMemset = 1;

hipError_t legacySyncCall(int which, int* dst, int* hostSrc) {
  return which == kLegacyMemcpy ? hipMemcpy(dst, hostSrc, kN * sizeof(int), hipMemcpyHostToDevice)
                                : hipMemset(dst, 0, kN * sizeof(int));
}

struct JoinedCaptureResult {
  hipError_t legacyErr = hipSuccess;
  hipError_t endErr = hipSuccess;
  hipGraph_t graph = nullptr;
};

// Captures on a non-blocking origin stream, joins a second stream (blocking or non-blocking)
// through an event wait, rejoins the origin, then makes a legacy stream sync call while the
// capture is still active, and ends the capture.
JoinedCaptureResult captureWithJoinedStream(hipStreamCaptureMode mode, bool blockingJoiner,
                                            int legacyCall) {
  JoinedCaptureResult res;
  hipStream_t origin = nullptr, joiner = nullptr;
  hipEvent_t forkEvent = nullptr, joinEvent = nullptr;
  int *dA = nullptr, *dB = nullptr, *dC = nullptr, *hB = nullptr;

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipStreamCreateWithFlags(&origin, hipStreamNonBlocking));
  HIP_CHECK(
      hipStreamCreateWithFlags(&joiner, blockingJoiner ? hipStreamDefault : hipStreamNonBlocking));
  HIP_CHECK(hipEventCreateWithFlags(&forkEvent, hipEventDisableTiming));
  HIP_CHECK(hipEventCreateWithFlags(&joinEvent, hipEventDisableTiming));
  HIP_CHECK(hipMalloc(&dA, kN * sizeof(int)));
  HIP_CHECK(hipMalloc(&dB, kN * sizeof(int)));
  HIP_CHECK(hipMalloc(&dC, kN * sizeof(int)));
  hB = (int*)malloc(kN * sizeof(int));
  memset(hB, 0, kN * sizeof(int));

  HIP_CHECK(hipStreamBeginCapture(origin, mode));
  addKernel<<<(kN + 63) / 64, 64, 0, origin>>>(dA, dA, kN);
  HIP_CHECK(hipEventRecord(forkEvent, origin));
  HIP_CHECK(hipStreamWaitEvent(joiner, forkEvent, 0));  // joiner enters the capture
  addKernel<<<(kN + 63) / 64, 64, 0, joiner>>>(dC, dC, kN);
  HIP_CHECK(hipEventRecord(joinEvent, joiner));
  HIP_CHECK(hipStreamWaitEvent(origin, joinEvent, 0));  // rejoin the origin

  res.legacyErr = legacySyncCall(legacyCall, dB, hB);
  res.endErr = hipStreamEndCapture(origin, &res.graph);

  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipFree(dB));
  HIP_CHECK(hipFree(dC));
  free(hB);
  HIP_CHECK(hipEventDestroy(forkEvent));
  HIP_CHECK(hipEventDestroy(joinEvent));
  HIP_CHECK(hipStreamDestroy(joiner));
  HIP_CHECK(hipStreamDestroy(origin));
  return res;
}

}  // anonymous namespace

// ================================================================================================
/**
 * Test: hipDeviceSynchronize during a capture on a non-blocking stream.
 *
 * Expected (per CUDA, verified on NVIDIA hardware): the call fails with
 * hipErrorStreamCaptureUnsupported and the capture is invalidated. The non-blocking exemption
 * covers only the legacy stream sync APIs; a device-wide sync always invalidates, in every
 * capture mode.
 */
HIP_TEST_CASE(Unit_hipStreamBeginCapture_NonBlocking_DeviceSynchronize_Invalidates) {
  const hipStreamCaptureMode mode = GENERATE(
      hipStreamCaptureModeGlobal, hipStreamCaptureModeThreadLocal, hipStreamCaptureModeRelaxed);
  hipStream_t streamA = nullptr;
  int* dA = nullptr;
  hipGraph_t graphA = nullptr;

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipStreamCreateWithFlags(&streamA, hipStreamNonBlocking));
  HIP_CHECK(hipMalloc(&dA, kN * sizeof(int)));

  HIP_CHECK(hipStreamBeginCapture(streamA, mode));
  addKernel<<<(kN + 63) / 64, 64, 0, streamA>>>(dA, dA, kN);

  const hipError_t syncErr = hipDeviceSynchronize();
  const hipError_t endErr = hipStreamEndCapture(streamA, &graphA);

  INFO("mode=" << mode << " syncErr=" << syncErr << " endErr=" << endErr);
  REQUIRE(syncErr == hipErrorStreamCaptureUnsupported);
  REQUIRE(endErr == hipErrorStreamCaptureInvalidated);

  if (graphA) HIP_CHECK(hipGraphDestroy(graphA));
  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipStreamDestroy(streamA));
}

// ================================================================================================
/**
 * Test: legacy stream sync call while a BLOCKING stream has joined a non-blocking capture.
 *
 * The capture starts on a non-blocking stream; a blocking stream joins it through an event wait.
 * The blocking participant has an implicit dependency on the legacy stream.
 *
 * Expected (per CUDA, verified on NVIDIA hardware): hipMemcpy / hipMemset fail with
 * hipErrorStreamCaptureImplicit and the capture is invalidated, in every capture mode.
 */
HIP_TEST_CASE(Unit_hipStreamBeginCapture_BlockingJoiner_LegacySyncInvalidates) {
  const hipStreamCaptureMode mode = GENERATE(
      hipStreamCaptureModeGlobal, hipStreamCaptureModeThreadLocal, hipStreamCaptureModeRelaxed);
  const int legacyCall = GENERATE(kLegacyMemcpy, kLegacyMemset);

  JoinedCaptureResult res = captureWithJoinedStream(mode, /*blockingJoiner=*/true, legacyCall);

  INFO("mode=" << mode << " legacyCall=" << legacyCall << " legacyErr=" << res.legacyErr
               << " endErr=" << res.endErr);
  REQUIRE(res.legacyErr == hipErrorStreamCaptureImplicit);
  REQUIRE(res.endErr == hipErrorStreamCaptureInvalidated);

  if (res.graph) HIP_CHECK(hipGraphDestroy(res.graph));
}

// ================================================================================================
/**
 * Test: legacy stream sync call while a NON-blocking stream has joined a non-blocking capture.
 *
 * Every stream in the capture is non-blocking, so none has an implicit dependency on the
 * legacy stream.
 *
 * Expected (per CUDA, verified on NVIDIA hardware): hipMemcpy / hipMemset succeed and the
 * capture is not invalidated, in every capture mode.
 */
HIP_TEST_CASE(Unit_hipStreamBeginCapture_NonBlockingJoiner_LegacySyncDoesNotInvalidate) {
  const hipStreamCaptureMode mode = GENERATE(
      hipStreamCaptureModeGlobal, hipStreamCaptureModeThreadLocal, hipStreamCaptureModeRelaxed);
  const int legacyCall = GENERATE(kLegacyMemcpy, kLegacyMemset);

  JoinedCaptureResult res = captureWithJoinedStream(mode, /*blockingJoiner=*/false, legacyCall);

  INFO("mode=" << mode << " legacyCall=" << legacyCall << " legacyErr=" << res.legacyErr
               << " endErr=" << res.endErr);
  REQUIRE(res.legacyErr == hipSuccess);
  REQUIRE(res.endErr == hipSuccess);
  REQUIRE(res.graph != nullptr);

  if (res.graph) HIP_CHECK(hipGraphDestroy(res.graph));
}
