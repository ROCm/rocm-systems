/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip/hip_runtime_api.h>
#include <hip_test_common.hh>
#include <kernels.hh>
#include <resource_guards.hh>
#include <utils.hh>

HIP_TEST_CASE(Unit_hipStreamAttachMemAsync_Positive_Basic) {
  CHECK_MANAGED_MEMORY_SUPPORT

  StreamGuard stream(Streams::created);
  LinearAllocGuard<hipDeviceptr_t> managed(LinearAllocs::hipMallocManaged, kPageSize,
                                           hipMemAttachHost);

  HIP_CHECK(hipStreamAttachMemAsync(stream.stream(), managed.ptr(), 0));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
}

HIP_TEST_CASE(Unit_hipStreamAttachMemAsync_Positive_Pageable) {
  CHECK_MANAGED_MEMORY_SUPPORT

  if (!DeviceAttributesSupport(0, hipDeviceAttributePageableMemoryAccess)) {
    HIP_SKIP_TEST(HipTest::SkipReason::kPageableMemoryAccessUnsupported);
  }

  StreamGuard stream(Streams::created);
  LinearAllocGuard<hipDeviceptr_t> pageable(LinearAllocs::malloc, kPageSize);

  HIP_CHECK(hipStreamAttachMemAsync(stream.stream(), pageable.ptr(), kPageSize));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
}

// CUDA docs:
// If the cudaMemAttachGlobal flag is specified, the memory can be accessed by any stream on any
// device.
HIP_TEST_CASE(Unit_hipStreamAttachMemAsync_Positive_AttachGlobal) {
  CHECK_MANAGED_MEMORY_SUPPORT

  const auto device_count = HipTest::getDeviceCount();
  const auto stream_count = device_count < 2 ? 8 : device_count;

  std::vector<std::unique_ptr<StreamGuard>> streams;
  streams.reserve(stream_count);
  for (int i = 0; i < stream_count; ++i) {
    if (device_count > 1) {
      HIP_CHECK(hipSetDevice(i));
    }
    streams.push_back(std::make_unique<StreamGuard>(Streams::created));
  }

  LinearAllocGuard<int> managed_global(LinearAllocs::hipMallocManaged, sizeof(int) * stream_count,
                                       hipMemAttachHost);

  HIP_CHECK(hipStreamAttachMemAsync(
      nullptr, reinterpret_cast<hipDeviceptr_t*>(managed_global.ptr()), 0, hipMemAttachGlobal));
  HIP_CHECK(hipStreamSynchronize(nullptr));

  for (int i = 0; i < stream_count; ++i) {
    if (device_count > 1) {
      HIP_CHECK(hipSetDevice(i));
    }
    HipTest::launchKernel(Set, 1, 1, 0, streams.at(i)->stream(), managed_global.ptr() + i, i);
  }

  for (auto&& stream : streams) {
    HIP_CHECK(hipStreamSynchronize(stream->stream()));
  }

  for (int i = 0; i < stream_count; ++i) {
    REQUIRE(managed_global.ptr()[i] == i);
  }
}

// CUDA docs:
// If the cudaMemAttachHost flag is specified, the program makes a guarantee that it won't access
// the memory on the device from any stream on a device that has a zero value for the device
// attribute cudaDevAttrConcurrentManagedAccess.
HIP_TEST_CASE(Unit_hipStreamAttachMemAsync_Positive_AttachHost) {
  CHECK_MANAGED_MEMORY_SUPPORT

  if (DeviceAttributesSupport(0, hipDeviceAttributeConcurrentManagedAccess)) {
    HIP_SKIP_TEST(HipTest::SkipReason::kManagedNoConcurrentAccess);
  }

  StreamGuard stream(Streams::created);
  LinearAllocGuard<int> managed_global(LinearAllocs::hipMallocManaged, sizeof(int));
  LinearAllocGuard<int> managed_host(LinearAllocs::hipMallocManaged, sizeof(int));

  HIP_CHECK(hipStreamAttachMemAsync(
      stream.stream(), reinterpret_cast<hipDeviceptr_t*>(managed_host.ptr()), 0, hipMemAttachHost));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));

  HipTest::launchKernel(Set, 1, 1, 0, stream.stream(), managed_global.ptr(), 32);
  *managed_host.ptr() = 64;
  HIP_CHECK(hipStreamSynchronize(stream.stream()));

  REQUIRE(*managed_global.ptr() == 32);
  REQUIRE(*managed_host.ptr() == 64);
}

// CUDA docs:
// If the cudaMemAttachSingle flag is specified and stream is associated with a device that has a
// zero value for the device attribute cudaDevAttrConcurrentManagedAccess, the program makes a
// guarantee that it will only access the memory on the device from stream.
HIP_TEST_CASE(Unit_hipStreamAttachMemAsync_Positive_AttachSingle) {
  CHECK_MANAGED_MEMORY_SUPPORT

  if (DeviceAttributesSupport(0, hipDeviceAttributeConcurrentManagedAccess)) {
    HIP_SKIP_TEST(HipTest::SkipReason::kManagedNoConcurrentAccess);
  }

  StreamGuard stream1(Streams::created);
  StreamGuard stream2(Streams::created);

  LinearAllocGuard<int> managed_global(LinearAllocs::hipMallocManaged, sizeof(int));
  LinearAllocGuard<int> managed_single(LinearAllocs::hipMallocManaged, sizeof(int),
                                       hipMemAttachHost);

  HIP_CHECK(hipStreamAttachMemAsync(stream1.stream(),
                                    reinterpret_cast<hipDeviceptr_t*>(managed_single.ptr()), 0,
                                    hipMemAttachSingle));
  HIP_CHECK(hipStreamSynchronize(stream1.stream()));

  HipTest::launchKernel(Set, 1, 1, 0, stream1.stream(), managed_single.ptr(), 64);
  HIP_CHECK(hipStreamSynchronize(stream1.stream()));

  HipTest::launchKernel(Set, 1, 1, 0, stream2.stream(), managed_global.ptr(), 32);

  REQUIRE(*managed_single.ptr() == 64);
  *managed_single.ptr() = 128;

  HIP_CHECK(hipStreamSynchronize(stream2.stream()));

  REQUIRE(*managed_global.ptr() == 32);
  REQUIRE(*managed_single.ptr() == 128);
}

HIP_TEST_CASE(Unit_hipStreamAttachMemAsync_Negative_Parameters) {
  CHECK_MANAGED_MEMORY_SUPPORT

  StreamGuard stream(Streams::created);
  LinearAllocGuard<hipDeviceptr_t> managed(LinearAllocs::hipMallocManaged, kPageSize,
                                           hipMemAttachHost);

  SECTION("dev_ptr == nullptr") {
    HIP_CHECK_ERROR(hipStreamAttachMemAsync(stream.stream(), nullptr), hipErrorInvalidValue);
  }

  SECTION("length is not zero nor entire allocation size") {
    HIP_CHECK_ERROR(hipStreamAttachMemAsync(stream.stream(), managed.ptr(), kPageSize / 2),
                    hipErrorInvalidValue);
  }

  SECTION("invalid flags") {
    HIP_CHECK_ERROR(
        hipStreamAttachMemAsync(stream.stream(), managed.ptr(), 0,
                                hipMemAttachGlobal | hipMemAttachHost | hipMemAttachSingle),
        hipErrorInvalidValue);
  }

  SECTION("attach single to nullstream") {
    HIP_CHECK_ERROR(hipStreamAttachMemAsync(nullptr, managed.ptr(), 0, hipMemAttachSingle),
                    hipErrorInvalidValue);
  }

  SECTION("attach single to legacy stream") {
    HIP_CHECK_ERROR(hipStreamAttachMemAsync(hipStreamLegacy, managed.ptr(), 0, hipMemAttachSingle),
                    hipErrorInvalidValue);
  }

#if HT_AMD
  SECTION("dev_ptr is device memory") {
    LinearAllocGuard<hipDeviceptr_t> device(LinearAllocs::hipMalloc, kPageSize);
    HIP_CHECK_ERROR(hipStreamAttachMemAsync(stream.stream(), device.ptr(), 0),
                    hipErrorInvalidValue);
    HIP_CHECK_ERROR(hipStreamAttachMemAsync(stream.stream(), device.ptr(), kPageSize),
                    hipErrorInvalidValue);
  }

  SECTION("stream is capturing") {
    hipGraph_t graph = nullptr;
    HIP_CHECK(hipStreamBeginCapture(stream.stream(), hipStreamCaptureModeGlobal));
    HIP_CHECK_ERROR(hipStreamAttachMemAsync(stream.stream(), managed.ptr(), 0),
                    hipErrorStreamCaptureUnsupported);
    HIP_CHECK_ERROR(hipStreamEndCapture(stream.stream(), &graph), hipErrorStreamCaptureInvalidated);
  }

  SECTION("null stream while a blocking stream is capturing") {
    hipGraph_t graph = nullptr;
    HIP_CHECK(hipStreamBeginCapture(stream.stream(), hipStreamCaptureModeGlobal));
    HIP_CHECK_ERROR(hipStreamAttachMemAsync(nullptr, managed.ptr(), 0, hipMemAttachGlobal),
                    hipErrorStreamCaptureImplicit);
    HIP_CHECK_ERROR(hipStreamEndCapture(stream.stream(), &graph), hipErrorStreamCaptureInvalidated);
  }
#endif

  LinearAllocGuard<hipDeviceptr_t> pageable(LinearAllocs::malloc, kPageSize);

  if (!DeviceAttributesSupport(0, hipDeviceAttributePageableMemoryAccess)) {
    SECTION("dev_ptr is pageable memory") {
      HIP_CHECK_ERROR(hipStreamAttachMemAsync(stream.stream(), pageable.ptr(), kPageSize),
                      hipErrorInvalidValue);
    }
  } else {
    SECTION("length is zero for pageable memory") {
      HIP_CHECK_ERROR(hipStreamAttachMemAsync(stream.stream(), pageable.ptr(), 0),
                      hipErrorInvalidValue);
    }
  }
}

#if HT_AMD
// AMD devices don't restrict access to managed memory, so the association neither limits which
// streams can access the memory nor changes where it resides.
HIP_TEST_CASE(Unit_hipStreamAttachMemAsync_Positive_NoEffect) {
  CHECK_MANAGED_MEMORY_SUPPORT

  const unsigned int flags = GENERATE(hipMemAttachGlobal, hipMemAttachHost, hipMemAttachSingle);
  StreamGuard attached(Streams::created);
  StreamGuard other(Streams::created);
  LinearAllocGuard<int> managed(LinearAllocs::hipMallocManaged, kPageSize);

  int before = 0;
  HIP_CHECK(hipMemRangeGetAttribute(&before, sizeof(before), hipMemRangeAttributePreferredLocation,
                                    managed.ptr(), kPageSize));
  HIP_CHECK(hipStreamAttachMemAsync(attached.stream(), managed.ptr(), 0, flags));
  HIP_CHECK(hipStreamSynchronize(attached.stream()));
  int after = 0;
  HIP_CHECK(hipMemRangeGetAttribute(&after, sizeof(after), hipMemRangeAttributePreferredLocation,
                                    managed.ptr(), kPageSize));
  REQUIRE(after == before);

  HipTest::launchKernel(Set, 1, 1, 0, other.stream(), managed.ptr(), 42);
  HIP_CHECK(hipStreamSynchronize(other.stream()));
  REQUIRE(*managed.ptr() == 42);
}
#endif
