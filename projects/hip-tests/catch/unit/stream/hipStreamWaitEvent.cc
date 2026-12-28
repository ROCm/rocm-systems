/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
Testcase Scenarios :
Unit_hipStreamWaitEvent_Negative - Test unsuccessful hipStreamWaitEvent when either event or flags
are invalid Unit_hipStreamWaitEvent_Default - Test simple waiting for an event with
hipStreamWaitEvent api Unit_hipStreamWaitEvent_DifferentStreams - Test waiting for an event on a
different stream with hipStreamWaitEvent api
*/

#include <hip_test_common.hh>
#include <utils.hh>
HIP_TEST_CASE(Unit_hipStreamWaitEvent_Negative) {
  enum class StreamTestType { NullStream = 0, StreamPerThread, CreatedStream };

  auto streamType = GENERATE(StreamTestType::NullStream, StreamTestType::StreamPerThread,
                             StreamTestType::CreatedStream);

  hipStream_t stream{nullptr};
  hipEvent_t event{nullptr};

  if (streamType == StreamTestType::StreamPerThread) {
    stream = hipStreamPerThread;
  } else if (streamType == StreamTestType::CreatedStream) {
    HIP_CHECK(hipStreamCreate(&stream));
  }

  HIP_CHECK(hipEventCreate(&event));

  REQUIRE((stream != nullptr) != (streamType == StreamTestType::NullStream));
  REQUIRE(event != nullptr);

  SECTION("Invalid Event") {
    INFO("Running against Invalid Event");
    HIP_CHECK_ERROR(hipStreamWaitEvent(stream, nullptr, 0), hipErrorInvalidResourceHandle);
  }

  SECTION("Invalid Flags") {
    INFO("Running against Invalid Flags");
    constexpr unsigned flag = ~0u;
    REQUIRE(flag != 0);
    HIP_CHECK_ERROR(hipStreamWaitEvent(stream, event, flag), hipErrorInvalidValue);
  }

  HIP_CHECK(hipEventDestroy(event));

  if (streamType == StreamTestType::CreatedStream) {
    HIP_CHECK(hipStreamDestroy(stream));
  }
}

HIP_TEST_CASE(Unit_hipStreamWaitEvent_Default) {
  hipStream_t stream{nullptr};
  hipEvent_t waitEvent{nullptr};

  HIP_CHECK(hipStreamCreate(&stream));
  HIP_CHECK(hipEventCreate(&waitEvent));

  REQUIRE(stream != nullptr);
  REQUIRE(waitEvent != nullptr);

  LaunchDelayKernel(std::chrono::milliseconds(isQuickLevel() ? 100 : 2000), stream);

  HIP_CHECK(hipEventRecord(waitEvent, stream));

  // Make sure stream is waiting for data to be set
  HIP_CHECK_ERROR(hipEventQuery(waitEvent), hipErrorNotReady);

  HIP_CHECK(hipStreamWaitEvent(stream, waitEvent, 0));

  HIP_CHECK(hipStreamSynchronize(stream));

  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipEventDestroy(waitEvent));
}

HIP_TEST_CASE(Unit_hipStreamWaitEvent_DifferentStreams) {
  hipStream_t blockedStreamA{nullptr}, streamBlockedOnStreamA{nullptr}, unblockingStream{nullptr};
  hipEvent_t waitEvent{nullptr};

  HIP_CHECK(hipStreamCreate(&blockedStreamA));
  HIP_CHECK(hipStreamCreate(&streamBlockedOnStreamA));
  HIP_CHECK(hipStreamCreate(&unblockingStream));
  HIP_CHECK(hipEventCreate(&waitEvent));

  REQUIRE(blockedStreamA != nullptr);
  REQUIRE(streamBlockedOnStreamA != nullptr);
  REQUIRE(waitEvent != nullptr);

  LaunchDelayKernel(std::chrono::milliseconds(3000), blockedStreamA);

  HIP_CHECK(hipEventRecord(waitEvent, blockedStreamA));

  // Make sure stream is waiting for data to be set
  HIP_CHECK_ERROR(hipEventQuery(waitEvent), hipErrorNotReady);

  HIP_CHECK(hipStreamWaitEvent(streamBlockedOnStreamA, waitEvent, 0));

  LaunchDelayKernel(std::chrono::milliseconds(2000), streamBlockedOnStreamA);

  HIP_CHECK(hipStreamSynchronize(unblockingStream));

  HIP_CHECK(hipStreamSynchronize(blockedStreamA));

  // Make sure streamBlockedOnStreamA waited for event on blockedStreamA
  HIP_CHECK_ERROR(hipStreamQuery(streamBlockedOnStreamA), hipErrorNotReady);
  HIP_CHECK(hipStreamSynchronize(streamBlockedOnStreamA));

  // Check that both streams have finished
  HIP_CHECK(hipStreamQuery(blockedStreamA));
  HIP_CHECK(hipStreamQuery(streamBlockedOnStreamA));

  HIP_CHECK(hipStreamDestroy(blockedStreamA));
  HIP_CHECK(hipStreamDestroy(streamBlockedOnStreamA));
  HIP_CHECK(hipStreamDestroy(unblockingStream));
  HIP_CHECK(hipEventDestroy(waitEvent));
}

#if HT_AMD
/**
 * Test Description
 * ------------------------
 *    - ROCM-37091, ROCM-37093: stream APIs honour the capture state.
 */
HIP_TEST_CASE(Unit_hipStream_CaptureArgumentAndStateChecks) {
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
    HIP_CHECK(hipStreamDestroy(source));
    HIP_CHECK(hipStreamDestroy(capturing));
  }
}
#endif
