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
different stream with hipStreamWaitEvent api Unit_hipStreamWaitEvent_LegacyStreamEvent - Test
waiting for an event recorded on hipStreamLegacy
*/

#include <hip_test_common.hh>
#include <resource_guards.hh>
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

/**
 * Test Description
 * ------------------------
 *  - Record an event on hipStreamLegacy while a kernel holds that stream busy, then wait on the
 *    event from a created, null, legacy or per-thread stream. The wait succeeds, and work queued
 *    after it does not complete until the legacy stream is released (rocm-systems#11011).
 * Test source
 * ------------------------
 *  - unit/stream/hipStreamWaitEvent.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.0
 */
HIP_TEST_CASE(Unit_hipStreamWaitEvent_LegacyStreamEvent) {
  enum class WaitStream { Created, CreatedNonBlocking, Null, Legacy, PerThread };
  const auto wait_stream_type =
      GENERATE(WaitStream::Created, WaitStream::CreatedNonBlocking, WaitStream::Null,
               WaitStream::Legacy, WaitStream::PerThread);
  CAPTURE(static_cast<int>(wait_stream_type));

  StreamGuard created_stream(Streams::withFlags, wait_stream_type == WaitStream::CreatedNonBlocking
                                                     ? hipStreamNonBlocking
                                                     : hipStreamDefault);
  hipStream_t wait_stream = created_stream.stream();
  if (wait_stream_type == WaitStream::Null) {
    wait_stream = nullptr;
  } else if (wait_stream_type == WaitStream::Legacy) {
    wait_stream = hipStreamLegacy;
  } else if (wait_stream_type == WaitStream::PerThread) {
    wait_stream = hipStreamPerThread;
  }

  EventsGuard events(2);
  hipEvent_t recorded = events[0];
  hipEvent_t after_wait = events[1];
  LinearAllocGuard<int> release(LinearAllocs::hipHostMalloc, sizeof(int));
  *release.ptr() = 0;

  // The kernel gives up after kReleaseTimeoutSeconds, so a broken wait fails the test instead of
  // hanging the GPU.
  constexpr long long kReleaseTimeoutSeconds = 30;
  const long long timeout_ticks =
      kReleaseTimeoutSeconds * 1000000 * static_cast<long long>(SpinTicksPerUs());
  WaitForHostReleaseWithTimeout<<<1, 1, 0, hipStreamLegacy>>>(release.ptr(), timeout_ticks);
  HIP_CHECK(hipGetLastError());
  const auto record_error = hipEventRecord(recorded, hipStreamLegacy);
  const auto wait_error = hipStreamWaitEvent(wait_stream, recorded, 0);
  const auto record_after_error = hipEventRecord(after_wait, wait_stream);

  auto query_while_blocked = hipErrorNotReady;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds{100};
  while (query_while_blocked == hipErrorNotReady && std::chrono::steady_clock::now() < deadline) {
    query_while_blocked = hipEventQuery(after_wait);
  }

  __atomic_store_n(release.ptr(), 1, __ATOMIC_RELEASE);
  HIP_CHECK(hipStreamSynchronize(hipStreamLegacy));
  HIP_CHECK(hipStreamSynchronize(wait_stream));

  HIP_CHECK(record_error);
  HIP_CHECK(wait_error);
  HIP_CHECK(record_after_error);
  // The created, null, legacy and per-thread streams already wait for the legacy stream
  // implicitly, so this check tells a skipped wait apart only for the non-blocking stream.
  REQUIRE(query_while_blocked == hipErrorNotReady);
  HIP_CHECK(hipEventQuery(after_wait));
}
