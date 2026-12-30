/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>

/**
 * Test Description
 * ------------------------
 *    - ROCM-36993, ROCM-37037, ROCM-37091, ROCM-37093, ROCM-37085, ROCM-37086, ROCM-36554:
 *      APIs validate the stream capture state.
 */
HIP_TEST_CASE(Unit_hipStreamCapture_Negative_Validation) {
  SECTION("ROCM-36993 hipDrvMemcpy2DUnaligned") {
    void* src = nullptr;
    void* dst = nullptr;
    HIP_CHECK(hipMalloc(&src, 64));
    HIP_CHECK(hipMalloc(&dst, 64));
    hip_Memcpy2D copy = {};
    copy.srcMemoryType = hipMemoryTypeDevice;
    copy.dstMemoryType = hipMemoryTypeDevice;
    copy.srcDevice = reinterpret_cast<hipDeviceptr_t>(src);
    copy.dstDevice = reinterpret_cast<hipDeviceptr_t>(dst);
    copy.srcPitch = copy.dstPitch = copy.WidthInBytes = 16;
    copy.Height = 1;
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    HIP_CHECK_ERROR(hipDrvMemcpy2DUnaligned(&copy), hipErrorStreamCaptureImplicit);
    hipGraph_t graph = nullptr;
    HIP_CHECK_ERROR(hipStreamEndCapture(stream, &graph), hipErrorStreamCaptureInvalidated);
    (void)hipGetLastError();
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipFree(src));
    HIP_CHECK(hipFree(dst));
  }
  SECTION("ROCM-37037 hipMemcpy3DPeer") {
    void* src = nullptr;
    void* dst = nullptr;
    HIP_CHECK(hipMalloc(&src, 64));
    HIP_CHECK(hipMalloc(&dst, 64));
    // The capture check precedes the copy, so one device is enough.
    hipMemcpy3DPeerParms params = {};
    params.srcPtr = make_hipPitchedPtr(src, 16, 16, 1);
    params.dstPtr = make_hipPitchedPtr(dst, 16, 16, 1);
    params.extent = make_hipExtent(16, 1, 1);
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    HIP_CHECK_ERROR(hipMemcpy3DPeer(&params), hipErrorStreamCaptureImplicit);
    hipGraph_t graph = nullptr;
    HIP_CHECK_ERROR(hipStreamEndCapture(stream, &graph), hipErrorStreamCaptureInvalidated);
    (void)hipGetLastError();
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipFree(src));
    HIP_CHECK(hipFree(dst));
  }
  SECTION("ROCM-37091 external wait outside capture") {
    hipStream_t recorder, waiter;
    hipEvent_t event;
    HIP_CHECK(hipStreamCreate(&recorder));
    HIP_CHECK(hipStreamCreate(&waiter));
    HIP_CHECK(hipEventCreate(&event));
    HIP_CHECK(hipEventRecord(event, recorder));

    HIP_CHECK(hipStreamWaitEvent(waiter, event, hipEventWaitExternal));
    HIP_CHECK(hipStreamWaitEvent(nullptr, event, hipEventWaitExternal));
    HIP_CHECK(hipStreamSynchronize(waiter));

    HIP_CHECK(hipEventDestroy(event));
    HIP_CHECK(hipStreamDestroy(recorder));
    HIP_CHECK(hipStreamDestroy(waiter));
  }
  SECTION("ROCM-37091 external wait on invalidated capture") {
    hipStream_t recorder, capturing;
    hipEvent_t event;
    HIP_CHECK(hipStreamCreate(&recorder));
    HIP_CHECK(hipStreamCreate(&capturing));
    HIP_CHECK(hipEventCreate(&event));
    HIP_CHECK(hipEventRecord(event, recorder));

    HIP_CHECK(hipStreamBeginCapture(capturing, hipStreamCaptureModeGlobal));
    // Synchronizing a capturing stream invalidates its capture.
    HIP_CHECK_ERROR(hipStreamSynchronize(capturing), hipErrorStreamCaptureUnsupported);
    // The invalidated capture must be reported, not turned into a normal wait.
    HIP_CHECK_ERROR(hipStreamWaitEvent(capturing, event, hipEventWaitExternal),
                    hipErrorStreamCaptureInvalidated);

    hipGraph_t graph = nullptr;
    HIP_CHECK_ERROR(hipStreamEndCapture(capturing, &graph), hipErrorStreamCaptureInvalidated);
    (void)hipGetLastError();
    HIP_CHECK(hipEventDestroy(event));
    HIP_CHECK(hipStreamDestroy(recorder));
    HIP_CHECK(hipStreamDestroy(capturing));
  }
  SECTION("ROCM-37093 invalid attribute during capture") {
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));

    hipStreamAttrValue value = {};
    HIP_CHECK_ERROR(hipStreamSetAttribute(stream, static_cast<hipStreamAttrID>(99999), &value),
                    hipErrorInvalidValue);
    hipStreamCaptureStatus status;
    HIP_CHECK(hipStreamIsCapturing(stream, &status));
    REQUIRE(status == hipStreamCaptureStatusActive);

    hipGraph_t graph = nullptr;
    HIP_CHECK(hipStreamEndCapture(stream, &graph));
    HIP_CHECK(hipGraphDestroy(graph));
    HIP_CHECK(hipStreamDestroy(stream));
  }
  SECTION("ROCM-37093 copy attributes into a capturing stream") {
    hipStream_t source, capturing;
    HIP_CHECK(hipStreamCreate(&source));
    HIP_CHECK(hipStreamCreate(&capturing));
    HIP_CHECK(hipStreamBeginCapture(capturing, hipStreamCaptureModeThreadLocal));

    HIP_CHECK_ERROR(hipStreamCopyAttributes(capturing, source), hipErrorStreamCaptureUnsupported);

    hipGraph_t graph = nullptr;
    HIP_CHECK_ERROR(hipStreamEndCapture(capturing, &graph), hipErrorStreamCaptureInvalidated);
    (void)hipGetLastError();
    HIP_CHECK(hipStreamDestroy(source));
    HIP_CHECK(hipStreamDestroy(capturing));
  }
  SECTION("ROCM-37085 invalidated capture") {
    hipStream_t stream;
    hipEvent_t event;
    HIP_CHECK(hipStreamCreate(&stream));
    HIP_CHECK(hipEventCreate(&event));
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    HIP_CHECK_ERROR(hipStreamSynchronize(stream), hipErrorStreamCaptureUnsupported);

    HIP_CHECK_ERROR(hipEventRecord(event, stream), hipErrorStreamCaptureInvalidated);

    hipGraph_t graph = nullptr;
    HIP_CHECK_ERROR(hipStreamEndCapture(stream, &graph), hipErrorStreamCaptureInvalidated);
    (void)hipGetLastError();
    HIP_CHECK(hipEventDestroy(event));
    HIP_CHECK(hipStreamDestroy(stream));
  }
  SECTION("ROCM-37086 event from another device") {
    // Not HIP_SKIP_TEST: that would report the other sections as skipped too.
    if (HipTest::getDeviceCount() < 2) {
      return;
    }
    hipEvent_t event;
    HIP_CHECK(hipSetDevice(1));
    HIP_CHECK(hipEventCreate(&event));
    HIP_CHECK(hipSetDevice(0));
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));

    HIP_CHECK_ERROR(hipEventRecord(event, stream), hipErrorInvalidResourceHandle);
    HIP_CHECK(hipEventRecordWithFlags(event, stream, hipEventRecordExternal));

    // The rejected record leaves the capture valid, and only the external one adds a node.
    hipGraph_t graph = nullptr;
    HIP_CHECK(hipStreamEndCapture(stream, &graph));
    size_t numNodes = 0;
    HIP_CHECK(hipGraphGetNodes(graph, nullptr, &numNodes));
    REQUIRE(numNodes == 1);
    hipGraphExec_t exec = nullptr;
    HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP_CHECK(hipGraphLaunch(exec, stream));
    HIP_CHECK(hipEventSynchronize(event));
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipGraphExecDestroy(exec));
    HIP_CHECK(hipGraphDestroy(graph));
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipEventDestroy(event));
  }
  SECTION("ROCM-36554 prefetch on a capturing stream") {
    int managed = 0;
    HIP_CHECK(hipDeviceGetAttribute(&managed, hipDeviceAttributeManagedMemory, 0));
    if (!managed) {
      return;
    }
    void* memory = nullptr;
    HIP_CHECK(hipMallocManaged(&memory, 4096));
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    const auto mode = GENERATE(hipStreamCaptureModeGlobal, hipStreamCaptureModeThreadLocal,
                               hipStreamCaptureModeRelaxed);
    const bool useV2 = GENERATE(false, true);
    hipMemLocation location;
    location.type = hipMemLocationTypeDevice;
    location.id = 0;

    HIP_CHECK(hipStreamBeginCapture(stream, mode));
    HIP_CHECK_ERROR(useV2 ? hipMemPrefetchAsync_v2(memory, 4096, location, 0, stream)
                          : hipMemPrefetchAsync(memory, 4096, 0, stream),
                    hipErrorStreamCaptureUnsupported);
    hipGraph_t graph = nullptr;
    HIP_CHECK_ERROR(hipStreamEndCapture(stream, &graph), hipErrorStreamCaptureInvalidated);
    (void)hipGetLastError();

    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipFree(memory));
  }
}
