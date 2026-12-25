/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * @addtogroup hipModuleLaunchCooperativeKernelMultiDevice
 * hipModuleLaunchCooperativeKernelMultiDevice
 * @{
 * @ingroup ModuleTest
 * `hipModuleLaunchCooperativeKernelMultiDevice(hipFunctionLaunchParams* launchParamsList, unsigned
 * int numDevices, unsigned int flags)` -
 * Launches kernels on multiple devices where thread blocks can cooperate and synchronize as they
 * execute.
 */

#include <array>

#include <hip_test_common.hh>
#include <resource_guards.hh>
#include <utils.hh>

#include "hip_module_launch_kernel_common.hh"

/**
 * Test Description
 * ------------------------
 *  - Tests `hipModuleLaunchCooperativeKernel` for a cooperative kernel with no parameters.
 * Test source
 * ------------------------
 *  - unit/module/hipModuleLaunchCooperativeKernelMultiDevice.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 5.5
 */
HIP_TEST_CASE(Unit_hipModuleLaunchCooperativeKernelMultiDevice_Positive_Basic) {
  auto mg = ModuleGuard::InitModule("launch_kernel_module.code");
  if (!DeviceAttributesSupport(0, hipDeviceAttributeCooperativeLaunch)) {
    HIP_SKIP_TEST(HipTest::SkipReason::kCooperativeLaunchUnsupported);
  }

  const auto device_count = HipTest::getDeviceCount();

  std::vector<hipFunctionLaunchParams> params_list(device_count);
  std::vector<hipStream_t> streams_list(device_count);
  std::vector<hipModule_t> modules_list(device_count);

  for (int index = 0; index < device_count; index++) {
    HIP_CHECK(hipSetDevice(index));
    HIP_CHECK(hipStreamCreate(&streams_list[index]));
    HIP_CHECK(hipModuleLoad(&modules_list[index], "launch_kernel_module.code"));
  }

  HIP_CHECK(hipSetDevice(0));
  for (int index = 0; index < device_count; index++) {
    hipFunction_t kernelFunction;
    HIP_CHECK(hipModuleGetFunction(&kernelFunction, modules_list[index], "CoopKernel"));
    params_list[index].function = kernelFunction;
    params_list[index].gridDimX = 1;
    params_list[index].gridDimY = 1;
    params_list[index].gridDimZ = 1;
    params_list[index].blockDimX = 1;
    params_list[index].blockDimY = 1;
    params_list[index].blockDimZ = 1;
    params_list[index].kernelParams = nullptr;
    params_list[index].sharedMemBytes = 0;
    params_list[index].hStream = streams_list[index];
  }

  HIP_CHECK(hipModuleLaunchCooperativeKernelMultiDevice(params_list.data(), device_count, 0u));

  for (const auto params : params_list) {
    HIP_CHECK(hipStreamSynchronize(params.hStream));
  }

  for (int index = 0; index < device_count; index++) {
    HIP_CHECK(hipStreamDestroy(params_list[index].hStream));
    HIP_CHECK(hipModuleUnload(modules_list[index]));
  }
}

/**
 * Test Description
 * ------------------------
 *  - Negative parameters test for `hipModuleLaunchCooperativeKernelMultiDevice`.
 * Test source
 * ------------------------
 *  - unit/module/hipModuleLaunchCooperativeKernelMultiDevice.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 5.5
 */
HIP_TEST_CASE(Unit_hipModuleLaunchCooperativeKernelMultiDevice_Negative_Parameters) {
  auto mg = ModuleGuard::InitModule("launch_kernel_module.code");
  if (!DeviceAttributesSupport(0, hipDeviceAttributeCooperativeLaunch)) {
    HIP_SKIP_TEST(HipTest::SkipReason::kCooperativeLaunchUnsupported);
  }

  const auto device_count = HipTest::getDeviceCount();

  std::vector<hipFunctionLaunchParams> params_list(device_count);
  std::vector<hipStream_t> streams_list(device_count);
  std::vector<hipModule_t> modules_list(device_count);

  for (int index = 0; index < device_count; index++) {
    HIP_CHECK(hipSetDevice(index));
    HIP_CHECK(hipStreamCreate(&streams_list[index]));
    HIP_CHECK(hipModuleLoad(&modules_list[index], "launch_kernel_module.code"));
  }

  HIP_CHECK(hipSetDevice(0));
  for (int index = 0; index < device_count; index++) {
    hipFunction_t kernelFunction;
    HIP_CHECK(hipModuleGetFunction(&kernelFunction, modules_list[index], "CoopKernel"));
    params_list[index].function = kernelFunction;
    params_list[index].gridDimX = 1;
    params_list[index].gridDimY = 1;
    params_list[index].gridDimZ = 1;
    params_list[index].blockDimX = 1;
    params_list[index].blockDimY = 1;
    params_list[index].blockDimZ = 1;
    params_list[index].kernelParams = nullptr;
    params_list[index].sharedMemBytes = 0;
    params_list[index].hStream = streams_list[index];
  }

  SECTION("launchParamsList == nullptr") {
    HIP_CHECK_ERROR(hipModuleLaunchCooperativeKernelMultiDevice(nullptr, device_count, 0u),
                    hipErrorInvalidValue);
  }

  SECTION("numDevices == 0") {
    HIP_CHECK_ERROR(hipModuleLaunchCooperativeKernelMultiDevice(params_list.data(), 0, 0u),
                    hipErrorInvalidValue);
  }

  SECTION("invalid flags") {
    HIP_CHECK_ERROR(
        hipModuleLaunchCooperativeKernelMultiDevice(params_list.data(), device_count, 999),
        hipErrorInvalidValue);
  }

  SECTION("Legacy default stream") {
    auto params = params_list.front();
    params.hStream = hipStreamLegacy;
    HIP_CHECK_ERROR(hipModuleLaunchCooperativeKernelMultiDevice(&params, 1u, 0u),
                    hipErrorInvalidResourceHandle);
    (void)hipGetLastError();
  }

  if (device_count > 1) {
    SECTION("launchParamsList.func doesn't match across all devices") {
      params_list[1].function = GetKernel(mg.module(), "NOPKernel");
#if HT_AMD
      HIP_CHECK_ERROR(
          hipModuleLaunchCooperativeKernelMultiDevice(params_list.data(), device_count, 0u),
          hipErrorInvalidDevice);
#else
      HIP_CHECK_ERROR(
          hipModuleLaunchCooperativeKernelMultiDevice(params_list.data(), device_count, 0u),
          hipErrorInvalidResourceHandle);
#endif
    }

    SECTION("launchParamsList.gridDim doesn't match across all kernels") {
      params_list[1].gridDimX = 2;
      HIP_CHECK_ERROR(
          hipModuleLaunchCooperativeKernelMultiDevice(params_list.data(), device_count, 0u),
          hipErrorInvalidValue);
    }

    SECTION("launchParamsList.blockDim doesn't match across all kernels") {
      params_list[1].blockDimX = 2;
      HIP_CHECK_ERROR(
          hipModuleLaunchCooperativeKernelMultiDevice(params_list.data(), device_count, 0u),
          hipErrorInvalidValue);
    }

    SECTION("launchParamsList.sharedMem doesn't match across all kernels") {
      params_list[1].sharedMemBytes = 1024;
      HIP_CHECK_ERROR(
          hipModuleLaunchCooperativeKernelMultiDevice(params_list.data(), device_count, 0u),
          hipErrorInvalidValue);
    }
    SECTION("Stream doesn't match across all devices") {
      HIP_CHECK(hipStreamDestroy(params_list[1].hStream));
      HIP_CHECK(hipStreamCreate(&params_list[1].hStream));
#if HT_AMD
      HIP_CHECK_ERROR(
          hipModuleLaunchCooperativeKernelMultiDevice(params_list.data(), device_count, 0u),
          hipErrorInvalidDevice);
#else
      HIP_CHECK_ERROR(
          hipModuleLaunchCooperativeKernelMultiDevice(params_list.data(), device_count, 0u),
          hipErrorInvalidResourceHandle);
#endif
    }
  }

  for (int index = 0; index < device_count; index++) {
    HIP_CHECK(hipStreamDestroy(params_list[index].hStream));
    HIP_CHECK(hipModuleUnload(modules_list[index]));
  }
}

/**
 * Test Description
 * ------------------------
 *  - Tries running `hipModuleLaunchCooperativeKernelMultiDevice` with multiple kernels on the same
 * device.
 * Test source
 * ------------------------
 *  - unit/module/hipModuleLaunchCooperativeKernelMultiDevice.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 5.5
 */
HIP_TEST_CASE(Unit_hipModuleLaunchCooperativeKernelMultiDevice_Negative_MultiKernelSameDevice) {
  auto mg = ModuleGuard::InitModule("launch_kernel_module.code");
  if (!DeviceAttributesSupport(0, hipDeviceAttributeCooperativeLaunch)) {
    HIP_SKIP_TEST(HipTest::SkipReason::kCooperativeLaunchUnsupported);
  }

  int device_count;
  HIP_CHECK(hipGetDeviceCount(&device_count));
  if (device_count < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }
  std::vector<hipFunctionLaunchParams> params_list(device_count);
  std::vector<hipModule_t> modules_list(device_count);

  for (int index = 0; index < device_count; index++) {
    HIP_CHECK(hipSetDevice(index));
    HIP_CHECK(hipModuleLoad(&modules_list[index], "launch_kernel_module.code"));
  }

  HIP_CHECK(hipSetDevice(0));
  for (int index = 0; index < device_count; index++) {
    hipFunction_t kernelFunction;
    HIP_CHECK(hipModuleGetFunction(&kernelFunction, modules_list[index], "CoopKernel"));
    params_list[index].function = kernelFunction;
    params_list[index].gridDimX = 1;
    params_list[index].gridDimY = 1;
    params_list[index].gridDimZ = 1;
    params_list[index].blockDimX = 1;
    params_list[index].blockDimY = 1;
    params_list[index].blockDimZ = 1;
    params_list[index].kernelParams = nullptr;
    params_list[index].sharedMemBytes = 0;
    HIP_CHECK(hipStreamCreate(&params_list[index].hStream));
  }

#if HT_AMD
  HIP_CHECK_ERROR(hipModuleLaunchCooperativeKernelMultiDevice(params_list.data(), device_count, 0u),
                  hipErrorInvalidDevice);
#else
  HIP_CHECK_ERROR(hipModuleLaunchCooperativeKernelMultiDevice(params_list.data(), device_count, 0u),
                  hipErrorInvalidResourceHandle);
#endif

  for (int index = 0; index < device_count; index++) {
    HIP_CHECK(hipStreamDestroy(params_list[index].hStream));
    HIP_CHECK(hipModuleUnload(modules_list[index]));
  }
}

/**
 * Test Description
 * ------------------------
 *  - Verifies that `hipModuleLaunchCooperativeKernelMultiDevice` rejects stream capture
 *    across all capture modes and sync flags, invalidating active captures without
 *    enqueuing work or creating graph nodes, and also rejects already-invalidated streams.
 * Test source
 * ------------------------
 *  - unit/module/hipModuleLaunchCooperativeKernelMultiDevice.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 5.5
 */
HIP_TEST_CASE(Unit_hipModuleLaunchCooperativeKernelMultiDevice_Negative_StreamCapture) {
  CHECK_COOPERATIVE_MULTI_DEVICE_LAUNCH_SUPPORT

  auto mg = ModuleGuard::InitModule("launch_kernel_module.code");

  hipFunction_t kernel_func = GetKernel(mg.module(), "Kernel42");
  LinearAllocGuard<int> output_dev(LinearAllocs::hipMalloc, sizeof(int));
  int* output_ptr = output_dev.ptr();
  void* kernel_args[] = {&output_ptr};

  StreamGuard stream_guard(Streams::created);
  hipStream_t stream = stream_guard.stream();

  hipFunctionLaunchParams params{};
  params.function = kernel_func;
  params.gridDimX = 1;
  params.gridDimY = 1;
  params.gridDimZ = 1;
  params.blockDimX = 1;
  params.blockDimY = 1;
  params.blockDimZ = 1;
  params.sharedMemBytes = 0;
  params.hStream = stream;
  params.kernelParams = kernel_args;

  HIP_CHECK(hipMemsetAsync(output_ptr, 0, sizeof(int), stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  int expected = 0;

  SECTION("Direct control outside capture") {
    HIP_CHECK(hipModuleLaunchCooperativeKernelMultiDevice(&params, 1u, 0u));
    expected = 42;
  }

  SECTION("Launch during capture") {
    const bool invalidate_first = GENERATE(false, true);
    const auto mode = GENERATE(hipStreamCaptureModeGlobal, hipStreamCaptureModeThreadLocal,
                               hipStreamCaptureModeRelaxed);
    const unsigned int flags =
        GENERATE(0u, static_cast<unsigned int>(hipCooperativeLaunchMultiDeviceNoPreSync),
                 static_cast<unsigned int>(hipCooperativeLaunchMultiDeviceNoPostSync),
                 static_cast<unsigned int>(hipCooperativeLaunchMultiDeviceNoPreSync |
                                           hipCooperativeLaunchMultiDeviceNoPostSync));

    CAPTURE(mode, flags, invalidate_first);
    HIP_CHECK(hipStreamBeginCapture(stream, mode));

    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    HIP_CHECK(hipStreamIsCapturing(stream, &status));
    REQUIRE(status == hipStreamCaptureStatusActive);

    if (invalidate_first) {
      HIP_CHECK_ERROR(hipStreamSynchronize(stream), hipErrorStreamCaptureUnsupported);
      HIP_CHECK(hipStreamIsCapturing(stream, &status));
      REQUIRE(status == hipStreamCaptureStatusInvalidated);
    }

    HIP_CHECK_ERROR(hipModuleLaunchCooperativeKernelMultiDevice(&params, 1u, flags),
                    hipErrorStreamCaptureUnsupported);

    HIP_CHECK(hipStreamIsCapturing(stream, &status));
    REQUIRE(status == hipStreamCaptureStatusInvalidated);

    hipGraph_t graph = nullptr;
    HIP_CHECK_ERROR(hipStreamEndCapture(stream, &graph), hipErrorStreamCaptureInvalidated);
    (void)hipGetLastError();
    REQUIRE(graph == nullptr);
  }

  int host_val = -1;
  HIP_CHECK(hipStreamSynchronize(stream));
  HIP_CHECK(hipMemcpy(&host_val, output_ptr, sizeof(int), hipMemcpyDeviceToHost));
  REQUIRE(host_val == expected);
}

/**
 * Test Description
 * ------------------------
 *  - Verifies on two GPUs that when the second participating stream is capturing,
 *    `hipModuleLaunchCooperativeKernelMultiDevice` fails with
 *    `hipErrorStreamCaptureUnsupported`, invalidates the capturing stream, and does
 *    not execute work on either device.
 * Test source
 * ------------------------
 *  - unit/module/hipModuleLaunchCooperativeKernelMultiDevice.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 5.5
 */
HIP_TEST_CASE(Unit_hipModuleLaunchCooperativeKernelMultiDevice_Negative_StreamCapture_MultiGpu) {
  int device_count = 0;
  HIP_CHECK(hipGetDeviceCount(&device_count));
  if (device_count < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  constexpr int kNumDevs = 2;
  for (int dev = 0; dev < kNumDevs; ++dev) {
    HIP_CHECK(hipSetDevice(dev));
    CHECK_COOPERATIVE_MULTI_DEVICE_LAUNCH_SUPPORT
  }

  const auto load_module_on = [](int dev) {
    HIP_CHECK(hipSetDevice(dev));
    return ModuleGuard::LoadModule("launch_kernel_module.code");
  };

  // Stream guards are declared last so they are destroyed first: destroying a stream ends any
  // capture left active by a failed assertion, and hipFree/hipModuleUnload fail during capture.
  std::array<ModuleGuard, kNumDevs> module_guards{{load_module_on(0), load_module_on(1)}};
  std::array<LinearAllocGuard<int>, kNumDevs> output_guards;
  std::array<StreamGuard, kNumDevs> stream_guards;

  std::array<hipStream_t, kNumDevs> streams{};
  std::array<int*, kNumDevs> outputs{};
  std::array<void*, kNumDevs> arg_ptrs{};
  std::array<hipFunctionLaunchParams, kNumDevs> params_list{};

  for (int dev = 0; dev < kNumDevs; ++dev) {
    HIP_CHECK(hipSetDevice(dev));
    output_guards[dev] = LinearAllocGuard<int>(LinearAllocs::hipMalloc, sizeof(int));
    stream_guards[dev] = StreamGuard(Streams::created);
    outputs[dev] = output_guards[dev].ptr();
    streams[dev] = stream_guards[dev].stream();
    arg_ptrs[dev] = &outputs[dev];

    params_list[dev].function = GetKernel(module_guards[dev].module(), "Kernel42");
    params_list[dev].gridDimX = 1;
    params_list[dev].gridDimY = 1;
    params_list[dev].gridDimZ = 1;
    params_list[dev].blockDimX = 1;
    params_list[dev].blockDimY = 1;
    params_list[dev].blockDimZ = 1;
    params_list[dev].sharedMemBytes = 0;
    params_list[dev].hStream = streams[dev];
    params_list[dev].kernelParams = &arg_ptrs[dev];
  }

  const unsigned int flags =
      GENERATE(0u, static_cast<unsigned int>(hipCooperativeLaunchMultiDeviceNoPreSync |
                                             hipCooperativeLaunchMultiDeviceNoPostSync));

  for (int dev = 0; dev < kNumDevs; ++dev) {
    HIP_CHECK(hipSetDevice(dev));
    HIP_CHECK(hipMemsetAsync(outputs[dev], 0, sizeof(int), streams[dev]));
    HIP_CHECK(hipStreamSynchronize(streams[dev]));
  }

  // Put the capturing stream second so an early dispatch on device 0 would be caught.
  HIP_CHECK(hipSetDevice(1));
  HIP_CHECK(hipStreamBeginCapture(streams[1], hipStreamCaptureModeGlobal));

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK_ERROR(hipModuleLaunchCooperativeKernelMultiDevice(params_list.data(), kNumDevs, flags),
                  hipErrorStreamCaptureUnsupported);

  hipStreamCaptureStatus status0 = hipStreamCaptureStatusActive;
  HIP_CHECK(hipStreamIsCapturing(streams[0], &status0));
  REQUIRE(status0 == hipStreamCaptureStatusNone);

  hipStreamCaptureStatus status1 = hipStreamCaptureStatusNone;
  HIP_CHECK(hipStreamIsCapturing(streams[1], &status1));
  REQUIRE(status1 == hipStreamCaptureStatusInvalidated);

  hipGraph_t graph = nullptr;
  HIP_CHECK_ERROR(hipStreamEndCapture(streams[1], &graph), hipErrorStreamCaptureInvalidated);
  (void)hipGetLastError();  // clear the sticky error left by the expected failures above
  REQUIRE(graph == nullptr);

  for (int dev = 0; dev < kNumDevs; ++dev) {
    HIP_CHECK(hipSetDevice(dev));
    HIP_CHECK(hipStreamSynchronize(streams[dev]));
    int host_val = -1;
    HIP_CHECK(hipMemcpy(&host_val, outputs[dev], sizeof(int), hipMemcpyDeviceToHost));
    REQUIRE(host_val == 0);
  }

  HIP_CHECK(hipSetDevice(0));
}

/**
 * End doxygen group ModuleTest.
 * @}
 */
