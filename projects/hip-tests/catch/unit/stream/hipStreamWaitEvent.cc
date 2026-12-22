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
Unit_hipStreamWaitEvent_CaptureIsolation - Test that a capturing stream waiting on an event recorded
outside the capture fails with hipErrorStreamCaptureIsolation unless hipEventWaitExternal is used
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

HIP_TEST_CASE(Unit_hipStreamWaitEvent_CaptureIsolation) {
  hipStream_t otherStream{nullptr}, captureStream{nullptr};
  hipEvent_t event{nullptr};
  hipGraph_t graph{nullptr};
  hipStreamCaptureStatus status{hipStreamCaptureStatusNone};

  HIP_CHECK(hipStreamCreateWithFlags(&otherStream, hipStreamNonBlocking));
  HIP_CHECK(hipStreamCreateWithFlags(&captureStream, hipStreamNonBlocking));
  HIP_CHECK(hipEventCreate(&event));

  SECTION("Event recorded on a different stream, default flags") {
    HIP_CHECK(hipEventRecord(event, otherStream));
    HIP_CHECK(hipStreamBeginCapture(captureStream, hipStreamCaptureModeGlobal));
    HIP_CHECK_ERROR(hipStreamWaitEvent(captureStream, event, hipEventWaitDefault),
                    hipErrorStreamCaptureIsolation);
    HIP_CHECK(hipStreamIsCapturing(captureStream, &status));
    REQUIRE(status == hipStreamCaptureStatusInvalidated);
    HIP_CHECK_ERROR(hipStreamWaitEvent(captureStream, event, hipEventWaitDefault),
                    hipErrorStreamCaptureInvalidated);
    HIP_CHECK_ERROR(hipStreamEndCapture(captureStream, &graph), hipErrorStreamCaptureInvalidated);
    REQUIRE(graph == nullptr);
  }

  SECTION("Event recorded on a different stream, external flag") {
    HIP_CHECK(hipEventRecord(event, otherStream));
    HIP_CHECK(hipStreamBeginCapture(captureStream, hipStreamCaptureModeGlobal));
    HIP_CHECK(hipStreamWaitEvent(captureStream, event, hipEventWaitExternal));
    HIP_CHECK(hipStreamIsCapturing(captureStream, &status));
    REQUIRE(status == hipStreamCaptureStatusActive);
    HIP_CHECK(hipStreamEndCapture(captureStream, &graph));
    REQUIRE(graph != nullptr);
    hipGraphNode_t node{nullptr};
    size_t numNodes = 1;
    hipGraphNodeType type{};
    HIP_CHECK(hipGraphGetNodes(graph, &node, &numNodes));
    REQUIRE(numNodes == 1);
    HIP_CHECK(hipGraphNodeGetType(node, &type));
    REQUIRE(type == hipGraphNodeTypeWaitEvent);
    HIP_CHECK(hipGraphDestroy(graph));
  }

  SECTION("Event recorded on the null stream, default flags") {
    HIP_CHECK(hipEventRecord(event, nullptr));
    HIP_CHECK(hipStreamBeginCapture(captureStream, hipStreamCaptureModeGlobal));
    HIP_CHECK_ERROR(hipStreamWaitEvent(captureStream, event, hipEventWaitDefault),
                    hipErrorStreamCaptureIsolation);
    HIP_CHECK_ERROR(hipStreamEndCapture(captureStream, &graph), hipErrorStreamCaptureInvalidated);
    REQUIRE(graph == nullptr);
  }

  SECTION("Event shared between processes, default flags") {
    hipEvent_t ipcEvent{nullptr};
    hipIpcEventHandle_t handle{};
    HIP_CHECK(hipEventCreateWithFlags(&ipcEvent, hipEventDisableTiming | hipEventInterprocess));
    HIP_CHECK(hipIpcGetEventHandle(&handle, ipcEvent));
    HIP_CHECK(hipStreamBeginCapture(captureStream, hipStreamCaptureModeGlobal));
    HIP_CHECK_ERROR(hipStreamWaitEvent(captureStream, ipcEvent, hipEventWaitDefault),
                    hipErrorStreamCaptureIsolation);
    HIP_CHECK_ERROR(hipStreamEndCapture(captureStream, &graph), hipErrorStreamCaptureInvalidated);
    HIP_CHECK(hipEventDestroy(ipcEvent));
  }

  // Consume the expected errors so they don't leak into a later case
  (void)hipGetLastError();
  HIP_CHECK(hipStreamSynchronize(otherStream));
  HIP_CHECK(hipEventDestroy(event));
  HIP_CHECK(hipStreamDestroy(captureStream));
  HIP_CHECK(hipStreamDestroy(otherStream));
}
