/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip_test_temp_path.hh>
#include <resource_guards.hh>

#include <algorithm>
#include <atomic>
#include <fstream>
#include <optional>
#include <thread>

namespace {
constexpr char kLibraryCodeObject[] = "library_code_load.code";

// hipLibraryLoadData builds lazily, so keep the caller's bytes through the first query. Tests may
// then invalidate the returned storage to verify that later device loads use the library's copy.
std::optional<std::vector<char>> LoadLibrary(hipLibrary_t* library, bool load_from_data) {
  if (!load_from_data) {
    HIP_CHECK(hipLibraryLoadFromFile(library, kLibraryCodeObject, nullptr, nullptr, 0, nullptr,
                                     nullptr, 0));
    return std::nullopt;
  }

  std::ifstream input(kLibraryCodeObject, std::ios::binary | std::ios::ate);
  REQUIRE(input.good());
  const std::streamsize image_size = input.tellg();
  REQUIRE(image_size > 0);
  std::vector<char> image(static_cast<size_t>(image_size));
  input.seekg(0, std::ios::beg);
  REQUIRE(input.read(image.data(), image_size).good());
  HIP_CHECK(hipLibraryLoadData(library, image.data(), nullptr, nullptr, 0, nullptr, nullptr, 0));
  return image;
}
}  // namespace

// Renamed from Unit_hip_library_load_co (which collided with the more
// comprehensive case of the same name in loadlib_co.cc). This case is
// specifically a positive smoke test for hipKernelSetAttribute(
// MAX_DYNAMIC_SHARED_SIZE_BYTES) followed by a kernel launch via
// hipKernelGetFunction.
HIP_TEST_CASE(Unit_hipKernelSetAttribute_Positive_LaunchAfterSet) {
  constexpr size_t size = 32;
  constexpr size_t size_overwrite = 8;
  std::vector<float> input1, input2;
  input1.resize(size);
  input2.resize(size);
  for (size_t i = 0; i < size; i++) {
    input1[i] = (i + 1) * 2;
    input2[i] = i;
  }

  float *d_in1, *d_in2, *d_out;
  HIP_CHECK(hipMalloc(&d_in1, sizeof(float) * size));
  HIP_CHECK(hipMalloc(&d_in2, sizeof(float) * size));
  HIP_CHECK(hipMalloc(&d_out, sizeof(float) * size));

  HIP_CHECK(hipMemset(d_out, 0, sizeof(float) * size));
  HIP_CHECK(hipMemcpy(d_in1, input1.data(), sizeof(float) * size, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_in2, input2.data(), sizeof(float) * size, hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  std::string lib_co = "library_code_load.code";

  hipLibrary_t library;
  hipFunction_t function;
  hipKernel_t kernel;

  HIP_CHECK(
      hipLibraryLoadFromFile(&library, lib_co.data(), nullptr, nullptr, 0, nullptr, nullptr, 0));
  HIP_CHECK(hipLibraryGetKernel(&kernel, library, "add_kernel"));
  HIP_CHECK(hipKernelGetFunction(&function, kernel));
  HIP_CHECK(hipKernelSetAttribute(HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES ,sizeof(float) * size_overwrite, kernel, 0));

  void* args[] = {&d_out, &d_in1, &d_in2};

  HIP_CHECK(hipLaunchKernel(function, 1, size, args, 0, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  HIP_CHECK(hipLibraryUnload(library));

  std::vector<float> out(size, 0);
  HIP_CHECK(hipMemcpy(out.data(), d_out, sizeof(float) * size, hipMemcpyDeviceToHost));
  for (size_t i = 0; i < size; i++) {
    float tmp = input1[i] + input2[i];
    INFO("Index: " << i << " cpu res: " << tmp << " gpu res: " << out[i]);
    REQUIRE(out[i] == tmp);
  }

  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipFree(d_in1));
  HIP_CHECK(hipFree(d_in2));
  HIP_CHECK(hipFree(d_out));
}

HIP_TEST_CASE(Unit_hipKernelSetAttribute_Positive_FunctionOverride) {
  HIP_CHECK(hipSetDevice(0));
  std::string code_object = "library_code_load.code";
  hipLibrary_t library = nullptr;
  hipKernel_t kernel = nullptr;
  hipFunction_t function = nullptr;

  HIP_CHECK(hipLibraryLoadFromFile(&library, code_object.c_str(), nullptr, nullptr, 0, nullptr,
                                   nullptr, 0));
  HIP_CHECK(hipLibraryGetKernel(&kernel, library, "add_kernel"));
  HIP_CHECK(hipKernelGetFunction(&function, kernel));

  HIP_CHECK(hipFuncSetAttribute(function, hipFuncAttributeMaxDynamicSharedMemorySize, 0));
  HIP_CHECK(
      hipKernelSetAttribute(HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 1, kernel, 0));

  int function_value = -1;
  int kernel_value = -1;
  HIP_CHECK(hipFuncGetAttribute(&function_value, HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                function));
  HIP_CHECK(hipKernelGetAttribute(&kernel_value, HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                  kernel, 0));
  REQUIRE(function_value == 0);
  REQUIRE(kernel_value == 1);

  HIP_CHECK(hipLibraryUnload(library));
}

HIP_TEST_CASE(Unit_hipKernelSetAttribute_Negative_Parameters) {
  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  std::string lib_co = "library_code_load.code";

  hipLibrary_t library;
  hipKernel_t kernel;

  HIP_CHECK(
      hipLibraryLoadFromFile(&library, lib_co.data(), nullptr, nullptr, 0, nullptr, nullptr, 0));
  HIP_CHECK(hipLibraryGetKernel(&kernel, library, "add_kernel"));

  int device_id = 0;

  SECTION("kernel == nullptr") {
    HIP_CHECK_ERROR(
        hipKernelSetAttribute(HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 0, nullptr,
                              device_id),
        hipErrorInvalidHandle);
  }

  SECTION("invalid attribute") {
    HIP_CHECK_ERROR(
        hipKernelSetAttribute(static_cast<hipFunction_attribute>(-1), 0, kernel, device_id),
        hipErrorInvalidValue);
  }

  SECTION("read-only attribute MAX_THREADS_PER_BLOCK") {
    HIP_CHECK_ERROR(
        hipKernelSetAttribute(HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, 0, kernel, device_id),
        hipErrorInvalidValue);
  }

  SECTION("read-only attribute NUM_REGS") {
    HIP_CHECK_ERROR(
        hipKernelSetAttribute(HIP_FUNC_ATTRIBUTE_NUM_REGS, 0, kernel, device_id),
        hipErrorInvalidValue);
  }

  SECTION("read-only attribute SHARED_SIZE_BYTES") {
    HIP_CHECK_ERROR(
        hipKernelSetAttribute(HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, 0, kernel, device_id),
        hipErrorInvalidValue);
  }

  SECTION("read-only attribute BINARY_VERSION") {
    HIP_CHECK_ERROR(
        hipKernelSetAttribute(HIP_FUNC_ATTRIBUTE_BINARY_VERSION, 0, kernel, device_id),
        hipErrorInvalidValue);
  }

  SECTION("MAX_DYNAMIC_SHARED_SIZE_BYTES negative value") {
    HIP_CHECK_ERROR(
        hipKernelSetAttribute(HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, -1, kernel,
                              device_id),
        hipErrorInvalidValue);
  }

  SECTION("invalid device id") {
    int device_count = 0;
    HIP_CHECK(hipGetDeviceCount(&device_count));
    HIP_CHECK_ERROR(
        hipKernelSetAttribute(HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 0, kernel,
                              device_count),
        hipErrorInvalidDevice);
  }

  HIP_CHECK(hipLibraryUnload(library));
  HIP_CHECK(hipStreamDestroy(stream));
  (void)hipGetLastError();
}

HIP_TEST_CASE(Unit_hipKernelGetFunction_Negative_Parameters) {
  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  std::string lib_co = "library_code_load.code";

  hipLibrary_t library;
  hipKernel_t kernel;

  HIP_CHECK(
      hipLibraryLoadFromFile(&library, lib_co.data(), nullptr, nullptr, 0, nullptr, nullptr, 0));
  HIP_CHECK(hipLibraryGetKernel(&kernel, library, "add_kernel"));

  SECTION("pFunc == nullptr") {
    HIP_CHECK_ERROR(hipKernelGetFunction(nullptr, kernel), hipErrorInvalidValue);
  }

  SECTION("kernel == nullptr") {
    hipFunction_t function;
    HIP_CHECK_ERROR(hipKernelGetFunction(&function, nullptr), hipErrorInvalidHandle);
  }

#if HT_AMD
  // AMD implementation rejects unregistered handles; CUDA does not promise an error after unload.
  SECTION("kernel after library unload") {
    hipFunction_t function = nullptr;
    HIP_CHECK(hipLibraryUnload(library));
    HIP_CHECK_ERROR(hipKernelGetFunction(&function, kernel), hipErrorInvalidHandle);
    library = nullptr;
  }
#endif

  if (library != nullptr) {
    HIP_CHECK(hipLibraryUnload(library));
  }
  HIP_CHECK(hipStreamDestroy(stream));
  (void)hipGetLastError();
}

// ROCM-34390: The same hipKernel_t must resolve and launch on every device, even after the
// caller overwrites the image passed to hipLibraryLoadData.
HIP_TEST_CASE(Unit_hipKernelGetFunction_Positive_CrossDevice) {
  int device_count = 0;
  HIP_CHECK(hipGetDeviceCount(&device_count));
  if (device_count < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  constexpr size_t size = 32;
  std::vector<float> input1(size), input2(size);
  for (size_t i = 0; i < size; i++) {
    input1[i] = (i + 1) * 2;
    input2[i] = i;
  }

  HIP_CHECK(hipSetDevice(1));
  const bool load_from_data = GENERATE(false, true);
  INFO("load method: " << (load_from_data ? "data" : "file"));
  hipLibrary_t library = nullptr;
  hipKernel_t kernel = nullptr;
  auto image = LoadLibrary(&library, load_from_data);
  HIP_CHECK(hipLibraryGetKernel(&kernel, library, "add_kernel"));
  if (image.has_value()) {
    std::fill(image->begin(), image->end(), 0);
  }

  for (int device = 0; device < device_count; device++) {
    INFO("device: " << device);
    HIP_CHECK(hipSetDevice(device));

    // The public kernel handle is library-wide and therefore stays unchanged.
    hipKernel_t current_kernel = nullptr;
    HIP_CHECK(hipLibraryGetKernel(&current_kernel, library, "add_kernel"));
    REQUIRE(current_kernel == kernel);

    // hipKernelGetFunction resolves that stable handle for the current device on every call.
    hipFunction_t function = nullptr;
    HIP_CHECK(hipKernelGetFunction(&function, kernel));
    REQUIRE(function != nullptr);

    LinearAllocGuard<float> d_out(LinearAllocs::hipMalloc, sizeof(float) * size);
    LinearAllocGuard<float> d_in1(LinearAllocs::hipMalloc, sizeof(float) * size);
    LinearAllocGuard<float> d_in2(LinearAllocs::hipMalloc, sizeof(float) * size);
    HIP_CHECK(hipMemset(d_out.ptr(), 0, sizeof(float) * size));
    HIP_CHECK(hipMemcpy(d_in1.ptr(), input1.data(), sizeof(float) * size, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_in2.ptr(), input2.data(), sizeof(float) * size, hipMemcpyHostToDevice));

    float* out_ptr = d_out.ptr();
    float* in1_ptr = d_in1.ptr();
    float* in2_ptr = d_in2.ptr();
    void* args[] = {&out_ptr, &in1_ptr, &in2_ptr};
    HIP_CHECK(hipModuleLaunchKernel(function, 1, 1, 1, size, 1, 1, 0, nullptr, args, nullptr));
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> out(size, 0);
    HIP_CHECK(hipMemcpy(out.data(), d_out.ptr(), sizeof(float) * size, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < size; i++) {
      INFO("index: " << i);
      REQUIRE(out[i] == input1[i] + input2[i]);
    }
  }

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipLibraryUnload(library));
}

#if HT_LINUX
/**
 * Test Description
 * ------------------------
 *  - After `hipLibraryGetKernel` succeeds on GPU 0 and the file is removed,
 *    `hipKernelGetFunction` must return a working function on GPU 1 and again on GPU 0.
 * Test source
 * ------------------------
 *  - unit/library/lib_attribute.cc
 * Test requirements
 * ------------------------
 *  - Two GPUs and Linux unlink semantics.
 */
HIP_TEST_CASE(Unit_hipLibraryLoadFromFile_Positive_CrossDeviceAfterUnlink) {
  if (HipTest::getDeviceCount() < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  HIP_CHECK(hipSetDevice(0));
  const auto path = hip_test::TempPath("hip-library", ".code");
  REQUIRE(fs::copy_file(kLibraryCodeObject, path));
  hipLibrary_t library = nullptr;
  HIP_CHECK(
      hipLibraryLoadFromFile(&library, path.c_str(), nullptr, nullptr, 0, nullptr, nullptr, 0));
  hipKernel_t kernel = nullptr;
  HIP_CHECK(hipLibraryGetKernel(&kernel, library, "read_d_var"));
  REQUIRE(fs::remove(path));

  for (int device : {1, 0}) {
    INFO("device: " << device);
    HIP_CHECK(hipSetDevice(device));
    hipFunction_t function = nullptr;
    HIP_CHECK(hipKernelGetFunction(&function, kernel));
    LinearAllocGuard<float> output(LinearAllocs::hipMalloc, sizeof(float));
    float* out = output.ptr();
    HIP_CHECK(hipMemset(out, 0, sizeof(float)));
    void* args[] = {&out};
    HIP_CHECK(hipModuleLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr));
    HIP_CHECK(hipDeviceSynchronize());
    float observed = 0;
    HIP_CHECK(hipMemcpy(&observed, out, sizeof(observed), hipMemcpyDeviceToHost));
    REQUIRE(observed == 1.0f);
  }
  HIP_CHECK(hipLibraryUnload(library));
}
#endif  // HT_LINUX

/**
 * Test Description
 * ------------------------
 *  - Concurrent first calls to `hipKernelGetFunction` on GPU 1 must yield functions that
 *    increment the same `d_var` to 1 and 2, while the launch on GPU 0 increments its own to 1.
 * Test source
 * ------------------------
 *  - unit/library/lib_attribute.cc
 * Test requirements
 * ------------------------
 *  - Two GPUs.
 */
HIP_TEST_CASE(Unit_hipKernelGetFunction_Positive_ConcurrentFirstUse) {
  if (HipTest::getDeviceCount() < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  HIP_CHECK(hipSetDevice(0));
  hipLibrary_t library = nullptr;
  LoadLibrary(&library, false);
  hipKernel_t kernel = nullptr;
  HIP_CHECK(hipLibraryGetKernel(&kernel, library, "read_modify_d_var"));
  LinearAllocGuard<float> original(LinearAllocs::hipMalloc, sizeof(float));

  HIP_CHECK(hipSetDevice(1));
  LinearAllocGuard<float> first(LinearAllocs::hipMalloc, sizeof(float));
  LinearAllocGuard<float> second(LinearAllocs::hipMalloc, sizeof(float));
  // A shared stream orders the non-atomic increments on GPU 1 without ordering the lookups.
  StreamGuard stream(Streams::created);

  constexpr int kParticipants = 3;
  std::atomic<int> ready{0};
  auto launch = [&](int device, hipStream_t target, float* out, float* observed) {
    // HIP_CHECK_THREAD can return early, so every participant must reach the gate first.
    const auto set_device_status = hipSetDevice(device);
    ++ready;
    while (ready < kParticipants) {
      std::this_thread::yield();
    }
    HIP_CHECK_THREAD(set_device_status);
    hipFunction_t function = nullptr;
    HIP_CHECK_THREAD(hipKernelGetFunction(&function, kernel));
    HIP_CHECK_THREAD(hipMemsetAsync(out, 0, sizeof(float), target));
    void* args[] = {&out};
    HIP_CHECK_THREAD(hipModuleLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, target, args, nullptr));
    HIP_CHECK_THREAD(hipStreamSynchronize(target));
    HIP_CHECK_THREAD(hipMemcpy(observed, out, sizeof(float), hipMemcpyDeviceToHost));
  };

  float original_value = 0, first_value = 0, second_value = 0;
  std::thread first_user(launch, 1, stream.stream(), first.ptr(), &first_value);
  std::thread second_user(launch, 1, stream.stream(), second.ptr(), &second_value);
  launch(0, nullptr, original.ptr(), &original_value);
  first_user.join();
  second_user.join();
  HIP_CHECK_THREAD_FINALIZE();
  REQUIRE(original_value == 1.0f);
  REQUIRE(std::min(first_value, second_value) == 1.0f);
  REQUIRE(std::max(first_value, second_value) == 2.0f);
  HIP_CHECK(hipLibraryUnload(library));
}

// hipLibraryGetModule returns the module for the current device. Switching devices changes its
// functions and ordinary globals, while the library's hipKernel_t and managed allocation stay
// stable.
HIP_TEST_CASE(Unit_hipLibraryGetModule_Positive_CrossDevice) {
  if (HipTest::getDeviceCount() < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  HIP_CHECK(hipSetDevice(1));
  hipLibrary_t library = nullptr;
  auto image = LoadLibrary(&library, GENERATE(false, true));

  hipModule_t original = nullptr;
  HIP_CHECK(hipLibraryGetModule(&original, library));
  if (image.has_value()) {
    std::fill(image->begin(), image->end(), 0);
  }
  hipFunction_t original_function = nullptr;
  HIP_CHECK(hipModuleGetFunction(&original_function, original, "add_kernel"));
  hipDeviceptr_t original_global = 0;
  HIP_CHECK(hipModuleGetGlobal(&original_global, nullptr, original, "d_var"));
  REQUIRE(original_global != 0);
  hipDeviceptr_t original_managed = 0;
  size_t managed_size = 0;
  HIP_CHECK(hipModuleGetGlobal(&original_managed, &managed_size, original, "m_var"));
  REQUIRE(original_managed != 0);

  HIP_CHECK(hipSetDevice(0));
  hipKernel_t kernel = nullptr;
  HIP_CHECK(hipLibraryGetKernel(&kernel, library, "add_kernel"));
  hipModule_t current = nullptr;
  HIP_CHECK(hipLibraryGetModule(&current, library));
  REQUIRE(current != original);

  hipFunction_t current_function = nullptr;
  HIP_CHECK(hipModuleGetFunction(&current_function, current, "add_kernel"));
  REQUIRE(current_function != original_function);
  hipFunction_t resolved = nullptr;
  HIP_CHECK(hipKernelGetFunction(&resolved, kernel));
  REQUIRE(resolved == current_function);
  hipFunction_t original_again = nullptr;
  HIP_CHECK(hipModuleGetFunction(&original_again, original, "add_kernel"));
  REQUIRE(original_again == original_function);

  unsigned int count = 0;
  HIP_CHECK(hipModuleGetFunctionCount(&count, current));
  REQUIRE(count > 0);
  std::vector<hipFunction_t> functions(count);
  HIP_CHECK(hipModuleEnumerateFunctions(functions.data(), count, current));
  REQUIRE(std::find(functions.begin(), functions.end(), current_function) != functions.end());

  // Ordinary globals must agree with the current module and differ from the original module.
  hipDeviceptr_t current_global = 0;
  HIP_CHECK(hipModuleGetGlobal(&current_global, nullptr, current, "d_var"));
  void* library_global = nullptr;
  HIP_CHECK(hipLibraryGetGlobal(&library_global, nullptr, library, "d_var"));
  REQUIRE(reinterpret_cast<void*>(current_global) == library_global);
  REQUIRE(current_global != original_global);
  hipDeviceptr_t original_global_again = 0;
  HIP_CHECK(hipModuleGetGlobal(&original_global_again, nullptr, original, "d_var"));
  REQUIRE(original_global_again == original_global);

  // Managed globals use one allocation even though each device has its own module.
  hipDeviceptr_t current_managed = 0;
  size_t current_managed_size = 0;
  HIP_CHECK(hipModuleGetGlobal(&current_managed, &current_managed_size, current, "m_var"));
  REQUIRE(current_managed == original_managed);
  REQUIRE(current_managed_size == managed_size);

  HIP_CHECK(hipSetDevice(1));
  hipKernel_t kernel_again = nullptr;
  HIP_CHECK(hipLibraryGetKernel(&kernel_again, library, "add_kernel"));
  REQUIRE(kernel_again == kernel);
  hipModule_t module_again = nullptr;
  HIP_CHECK(hipLibraryGetModule(&module_again, library));
  REQUIRE(module_again == original);
  // Modules returned by a library remain owned by that library.
  HIP_CHECK_ERROR(hipModuleUnload(original), hipErrorNotPermitted);
  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK_ERROR(hipModuleUnload(current), hipErrorNotPermitted);
  HIP_CHECK(hipLibraryUnload(library));
  (void)hipGetLastError();
}

// Runtime occupancy APIs accept a library hipKernel_t cast to their const void* argument.
HIP_TEST_CASE(Unit_hipLibraryKernel_RuntimeOccupancy) {
  HIP_CHECK(hipSetDevice(0));
  hipLibrary_t library = nullptr;
  LoadLibrary(&library, false);
  hipKernel_t kernel = nullptr;
  HIP_CHECK(hipLibraryGetKernel(&kernel, library, "read_d_var"));
  const auto handle = reinterpret_cast<const void*>(kernel);

  int blocks = 0;
  HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, handle, 1, 0));
  REQUIRE(blocks > 0);
  int flagged_blocks = 0;
  HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&flagged_blocks, handle, 1, 0,
                                                                  hipOccupancyDefault));
  REQUIRE(flagged_blocks == blocks);

  int grid_size = 0;
  int block_size = 0;
  HIP_CHECK(hipOccupancyMaxPotentialBlockSize(&grid_size, &block_size, handle, 0, 0));
  REQUIRE(grid_size > 0);
  REQUIRE(block_size > 0);

  size_t dynamic_size = 0;
  HIP_CHECK(hipOccupancyAvailableDynamicSMemPerBlock(&dynamic_size, handle, 1, 1));

  HIP_CHECK(hipLibraryUnload(library));
}

// Runtime function APIs accept a library hipKernel_t cast to their const void* argument.
HIP_TEST_CASE(Unit_hipLibraryKernel_RuntimeFunctionApis) {
  HIP_CHECK(hipSetDevice(0));
  hipLibrary_t library = nullptr;
  LoadLibrary(&library, false);
  hipKernel_t kernel = nullptr;
  HIP_CHECK(hipLibraryGetKernel(&kernel, library, "read_d_var"));
  const auto handle = reinterpret_cast<const void*>(kernel);

  hipFuncAttributes attributes{};
  HIP_CHECK(hipFuncGetAttributes(&attributes, handle));
  REQUIRE(attributes.maxThreadsPerBlock > 0);
  REQUIRE(attributes.binaryVersion > 0);

  for (int bytes : {512, 1024}) {
    HIP_CHECK(hipFuncSetAttribute(handle, hipFuncAttributeMaxDynamicSharedMemorySize, bytes));
    HIP_CHECK(hipFuncGetAttributes(&attributes, handle));
    REQUIRE(attributes.maxDynamicSharedSizeBytes == bytes);
  }
  HIP_CHECK(hipFuncSetCacheConfig(handle, hipFuncCachePreferNone));

  HIP_CHECK(hipLibraryUnload(library));
}

// The driver-style hipFuncGetAttribute API requires a concrete hipFunction_t.
HIP_TEST_CASE(Unit_hipLibraryKernel_DriverFunctionApiRejectsKernel) {
  HIP_CHECK(hipSetDevice(0));
  hipLibrary_t library = nullptr;
  LoadLibrary(&library, false);
  hipKernel_t kernel = nullptr;
  HIP_CHECK(hipLibraryGetKernel(&kernel, library, "read_d_var"));

  int attribute = 0;
  HIP_CHECK_ERROR(hipFuncGetAttribute(&attribute, HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                      reinterpret_cast<hipFunction_t>(kernel)),
                  hipErrorInvalidResourceHandle);

  HIP_CHECK(hipLibraryUnload(library));
  (void)hipGetLastError();
}

#if !HT_NVIDIA || CUDA_VERSION >= CUDA_12000
// Cluster-occupancy APIs must accept a library hipKernel_t cast to their const void* argument.
HIP_TEST_CASE(Unit_hipLibraryKernel_RuntimeClusterOccupancy) {
  hipDeviceProp_t properties{};
  HIP_CHECK(hipGetDeviceProperties(&properties, 0));
  if (!properties.clusterLaunch) {
    HIP_SKIP_TEST("Cluster launch is not supported on this device.");
  }

  HIP_CHECK(hipSetDevice(0));
  hipLibrary_t library = nullptr;
  LoadLibrary(&library, false);
  hipKernel_t kernel = nullptr;
  HIP_CHECK(hipLibraryGetKernel(&kernel, library, "read_d_var"));
  const auto handle = reinterpret_cast<const void*>(kernel);

  hipLaunchAttribute attribute{};
  attribute.id = hipLaunchAttributeClusterDimension;
  attribute.val.clusterDim = {1, 1, 1};
  hipLaunchConfig_t config{};
  config.gridDim = dim3(1);
  config.blockDim = dim3(1);
  config.attrs = &attribute;
  config.numAttrs = 1;

  int cluster_size = 0;
  HIP_CHECK(hipOccupancyMaxPotentialClusterSize(&cluster_size, handle, &config));
  REQUIRE(cluster_size > 0);
  int active_clusters = 0;
  HIP_CHECK(hipOccupancyMaxActiveClusters(&active_clusters, handle, &config));
  REQUIRE(active_clusters > 0);
  HIP_CHECK(hipLibraryUnload(library));
}
#endif

// hipLaunchCooperativeKernel accepts a library hipKernel_t cast to its const void* argument.
HIP_TEST_CASE(Unit_hipLibraryKernel_RuntimeCooperativeLaunch) {
  int supported = 0;
  HIP_CHECK(hipDeviceGetAttribute(&supported, hipDeviceAttributeCooperativeLaunch, 0));
  if (!supported) {
    HIP_SKIP_TEST(HipTest::SkipReason::kCooperativeLaunchUnsupported);
  }

  HIP_CHECK(hipSetDevice(0));
  hipLibrary_t library = nullptr;
  LoadLibrary(&library, false);
  hipKernel_t kernel = nullptr;
  HIP_CHECK(hipLibraryGetKernel(&kernel, library, "read_d_var"));
  StreamGuard stream(Streams::created);
  LinearAllocGuard<float> output(LinearAllocs::hipMalloc, sizeof(float));
  HIP_CHECK(hipMemset(output.ptr(), 0, sizeof(float)));
  float* out = output.ptr();
  void* args[] = {&out};

  HIP_CHECK(hipLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel), dim3(1), dim3(1),
                                       args, 0, stream.stream()));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  float observed = 0;
  HIP_CHECK(hipMemcpy(&observed, out, sizeof(float), hipMemcpyDeviceToHost));
  REQUIRE(observed == 1.0f);
  HIP_CHECK(hipLibraryUnload(library));
}

// The same library hipKernel_t must be valid in cooperative launch entries for multiple devices.
HIP_TEST_CASE(Unit_hipLibraryKernel_RuntimeMultiDeviceCooperativeLaunch) {
  constexpr int kDevices = 2;
#if HT_NVIDIA && CUDA_VERSION >= 13000
  // CUDA 13 removed the runtime entry point and the launch parameter type.
  HIP_CHECK_ERROR(hipLaunchCooperativeKernelMultiDevice(nullptr, kDevices, 0),
                  hipErrorNotSupported);
#else
  if (HipTest::getDeviceCount() < kDevices) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }
  for (int device = 0; device < kDevices; ++device) {
    hipDeviceProp_t properties{};
    HIP_CHECK(hipGetDeviceProperties(&properties, device));
    if (!properties.cooperativeMultiDeviceLaunch) {
      HIP_SKIP_TEST(HipTest::SkipReason::kCooperativeLaunchUnsupported);
    }
  }

  HIP_CHECK(hipSetDevice(0));
  hipLibrary_t library = nullptr;
  LoadLibrary(&library, false);
  hipKernel_t kernel = nullptr;
  HIP_CHECK(hipLibraryGetKernel(&kernel, library, "read_d_var"));
  std::vector<hipLaunchParams> launches(kDevices);
  std::vector<hipStream_t> streams(kDevices);
  std::vector<float*> outputs(kDevices);
  std::vector<std::vector<void*> > launch_args(kDevices, std::vector<void*>(1));

  for (int device = 0; device < kDevices; ++device) {
    HIP_CHECK(hipSetDevice(device));
    HIP_CHECK(hipStreamCreate(&streams[device]));
    HIP_CHECK(hipMalloc(&outputs[device], sizeof(float)));
    HIP_CHECK(hipMemset(outputs[device], 0, sizeof(float)));
    launch_args[device][0] = &outputs[device];
    launches[device].func = reinterpret_cast<void*>(kernel);
    launches[device].gridDim = dim3(1);
    launches[device].blockDim = dim3(1);
    launches[device].args = launch_args[device].data();
    launches[device].sharedMem = 0;
    launches[device].stream = streams[device];
  }

  HIP_CHECK(hipLaunchCooperativeKernelMultiDevice(launches.data(), kDevices, 0));
  for (int device = 0; device < kDevices; ++device) {
    HIP_CHECK(hipSetDevice(device));
    HIP_CHECK(hipStreamSynchronize(streams[device]));
    float observed = 0;
    HIP_CHECK(hipMemcpy(&observed, outputs[device], sizeof(float), hipMemcpyDeviceToHost));
    REQUIRE(observed == 1.0f);
    HIP_CHECK(hipFree(outputs[device]));
    HIP_CHECK(hipStreamDestroy(streams[device]));
  }
  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipLibraryUnload(library));
#endif
}

// Module launch resolves a cast library hipKernel_t for the stream's device, while a concrete
// hipFunction_t remains valid only for the device where it was obtained.
HIP_TEST_CASE(Unit_hipLibraryKernel_ModuleLaunchAcrossDevices) {
  if (HipTest::getDeviceCount() < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  HIP_CHECK(hipSetDevice(1));
  hipLibrary_t library = nullptr;
  LoadLibrary(&library, false);
  hipKernel_t kernel = nullptr;
  HIP_CHECK(hipLibraryGetKernel(&kernel, library, "read_d_var"));
  hipFunction_t original_function = nullptr;
  HIP_CHECK(hipKernelGetFunction(&original_function, kernel));

  HIP_CHECK(hipSetDevice(0));
  const auto handle = reinterpret_cast<hipFunction_t>(kernel);
  StreamGuard stream(Streams::created);
  LinearAllocGuard<float> output(LinearAllocs::hipMalloc, sizeof(float));
  HIP_CHECK(hipMemset(output.ptr(), 0, sizeof(float)));
  float* out = output.ptr();
  void* args[] = {&out};

  REQUIRE(hipModuleLaunchKernel(original_function, 1, 1, 1, 1, 1, 1, 0, stream.stream(), args,
                                nullptr) != hipSuccess);
  (void)hipGetLastError();
  HIP_CHECK(hipModuleLaunchKernel(handle, 1, 1, 1, 1, 1, 1, 0, stream.stream(), args, nullptr));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));

  float result = 0;
  HIP_CHECK(hipMemcpy(&result, out, sizeof(result), hipMemcpyDeviceToHost));
  REQUIRE(result == 1.0f);
  HIP_CHECK(hipLibraryUnload(library));
}

// Runtime launch accepts a cast library hipKernel_t after the current device changes.
HIP_TEST_CASE(Unit_hipLibraryKernel_RuntimeLaunchAcrossDevices) {
  if (HipTest::getDeviceCount() < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  HIP_CHECK(hipSetDevice(1));
  hipLibrary_t library = nullptr;
  LoadLibrary(&library, false);
  hipKernel_t kernel = nullptr;
  HIP_CHECK(hipLibraryGetKernel(&kernel, library, "read_d_var"));

  HIP_CHECK(hipSetDevice(0));
  const auto handle = reinterpret_cast<hipFunction_t>(kernel);
  StreamGuard stream(Streams::created);
  LinearAllocGuard<float> output(LinearAllocs::hipMalloc, sizeof(float));
  HIP_CHECK(hipMemset(output.ptr(), 0, sizeof(float)));
  float* out = output.ptr();
  void* args[] = {&out};

  HIP_CHECK(hipLaunchKernel(handle, dim3(1), dim3(1), args, 0, stream.stream()));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));

  float result = 0;
  HIP_CHECK(hipMemcpy(&result, out, sizeof(result), hipMemcpyDeviceToHost));
  REQUIRE(result == 1.0f);
  HIP_CHECK(hipLibraryUnload(library));
}

// Graph-node creation accepts a cast library hipKernel_t after the current device changes.
HIP_TEST_CASE(Unit_hipLibraryKernel_GraphNodeAcrossDevices) {
  if (HipTest::getDeviceCount() < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  HIP_CHECK(hipSetDevice(1));
  hipLibrary_t library = nullptr;
  LoadLibrary(&library, false);
  hipKernel_t kernel = nullptr;
  HIP_CHECK(hipLibraryGetKernel(&kernel, library, "read_d_var"));

  HIP_CHECK(hipSetDevice(0));
  const auto handle = reinterpret_cast<hipFunction_t>(kernel);
  StreamGuard stream(Streams::created);
  LinearAllocGuard<float> output(LinearAllocs::hipMalloc, sizeof(float));
  HIP_CHECK(hipMemset(output.ptr(), 0, sizeof(float)));
  float* out = output.ptr();
  void* args[] = {&out};

  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  hipKernelNodeParams params{};
  params.func = handle;
  params.gridDim = dim3(1);
  params.blockDim = dim3(1);
  params.kernelParams = args;
  hipGraphNode_t node = nullptr;
  HIP_CHECK(hipGraphAddKernelNode(&node, graph, nullptr, 0, &params));

  hipGraphExec_t exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(exec, stream.stream()));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipGraphExecDestroy(exec));
  HIP_CHECK(hipGraphDestroy(graph));

  float result = 0;
  HIP_CHECK(hipMemcpy(&result, out, sizeof(result), hipMemcpyDeviceToHost));
  REQUIRE(result == 1.0f);
  HIP_CHECK(hipLibraryUnload(library));
}

// Stream capture resolves a cast library hipKernel_t using the capture stream's device, even when
// another device is current.
HIP_TEST_CASE(Unit_hipLibraryKernel_StreamCaptureAcrossDevices) {
  if (HipTest::getDeviceCount() < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  HIP_CHECK(hipSetDevice(1));
  hipLibrary_t library = nullptr;
  LoadLibrary(&library, false);
  hipKernel_t kernel = nullptr;
  HIP_CHECK(hipLibraryGetKernel(&kernel, library, "read_d_var"));

  HIP_CHECK(hipSetDevice(0));
  const auto handle = reinterpret_cast<hipFunction_t>(kernel);
  StreamGuard stream(Streams::created);
  LinearAllocGuard<float> output(LinearAllocs::hipMalloc, sizeof(float));
  HIP_CHECK(hipMemset(output.ptr(), 0, sizeof(float)));
  float* out = output.ptr();
  void* args[] = {&out};

  HIP_CHECK(hipStreamBeginCapture(stream.stream(), hipStreamCaptureModeThreadLocal));
  HIP_CHECK(hipSetDevice(1));
  const auto status =
      hipModuleLaunchKernel(handle, 1, 1, 1, 1, 1, 1, 0, stream.stream(), args, nullptr);
  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(status);
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipStreamEndCapture(stream.stream(), &graph));
  REQUIRE(graph != nullptr);

  hipGraphExec_t exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(exec, stream.stream()));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  HIP_CHECK(hipGraphExecDestroy(exec));
  HIP_CHECK(hipGraphDestroy(graph));

  float result = 0;
  HIP_CHECK(hipMemcpy(&result, out, sizeof(result), hipMemcpyDeviceToHost));
  REQUIRE(result == 1.0f);
  HIP_CHECK(hipLibraryUnload(library));
}

// hipLibraryGetManaged returns one shared allocation; kernels resolved on every device must read
// and update the same contents.
HIP_TEST_CASE(Unit_hipKernelGetFunction_Positive_CrossDeviceManagedGlobal) {
  int device_count = 0;
  HIP_CHECK(hipGetDeviceCount(&device_count));
  if (device_count < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }
  for (int device = 0; device < device_count; device++) {
    CHECK_MANAGED_MEMORY_SUPPORT_ON_DEVICE(device)
  }

  HIP_CHECK(hipSetDevice(0));
  const bool load_from_data = GENERATE(false, true);
  INFO("load method: " << (load_from_data ? "data" : "file"));
  hipLibrary_t library = nullptr;
  auto image = LoadLibrary(&library, load_from_data);

  hipKernel_t writer_kernel = nullptr;
  hipKernel_t reader_kernel = nullptr;
  HIP_CHECK(hipLibraryGetKernel(&writer_kernel, library, "write_m_var"));
  HIP_CHECK(hipLibraryGetKernel(&reader_kernel, library, "read_m_var"));
  if (image.has_value()) {
    std::fill(image->begin(), image->end(), 0);
  }

  constexpr size_t size = 32;
  void* managed_ptr = nullptr;
  size_t managed_bytes = 0;
  HIP_CHECK(hipLibraryGetManaged(&managed_ptr, &managed_bytes, library, "m_var"));
  REQUIRE(managed_ptr != nullptr);
  REQUIRE(managed_bytes == sizeof(float) * size);

  for (int device = 0; device < device_count; device++) {
    INFO("device: " << device);

    // First use on the next device must not reinitialize the shared allocation.
    std::vector<float> seeded(size);
    for (size_t i = 0; i < size; i++) {
      seeded[i] = static_cast<float>(device * size + i + 100);
    }
    HIP_CHECK(hipMemcpy(managed_ptr, seeded.data(), managed_bytes, hipMemcpyHostToDevice));

    HIP_CHECK(hipSetDevice(device));
    hipFunction_t writer = nullptr;
    hipFunction_t reader = nullptr;
    HIP_CHECK(hipKernelGetFunction(&writer, writer_kernel));
    HIP_CHECK(hipKernelGetFunction(&reader, reader_kernel));

    LinearAllocGuard<float> output(LinearAllocs::hipMalloc, sizeof(float) * size);
    HIP_CHECK(hipMemset(output.ptr(), 0, output.size_bytes()));
    float* output_ptr = output.ptr();
    void* args[] = {&output_ptr};
    HIP_CHECK(hipModuleLaunchKernel(reader, 1, 1, 1, size, 1, 1, 0, nullptr, args, nullptr));
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> observed(size, 0);
    HIP_CHECK(hipMemcpy(observed.data(), output.ptr(), output.size_bytes(), hipMemcpyDeviceToHost));
    std::vector<float> managed_observed(size, 0);
    HIP_CHECK(
        hipMemcpy(managed_observed.data(), managed_ptr, managed_bytes, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < size; i++) {
      INFO("index: " << i);
      REQUIRE(observed[i] == seeded[i] + 1);
      REQUIRE(managed_observed[i] == seeded[i]);
    }

    HIP_CHECK(hipModuleLaunchKernel(writer, 1, 1, 1, size, 1, 1, 0, nullptr, nullptr, nullptr));
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(
        hipMemcpy(managed_observed.data(), managed_ptr, managed_bytes, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < size; i++) {
      INFO("index: " << i);
      REQUIRE(managed_observed[i] == static_cast<float>(i + 1));
    }
  }

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipLibraryUnload(library));
}

// Write each device module's global, resolve its reader function, and verify that the
// kernel observes the value written through hipLibraryGetGlobal.
HIP_TEST_CASE(Unit_hipLibraryGetGlobal_Positive_CrossDevice) {
  int device_count = 0;
  HIP_CHECK(hipGetDeviceCount(&device_count));
  if (device_count < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  HIP_CHECK(hipSetDevice(0));
  const bool load_from_data = GENERATE(false, true);
  INFO("load method: " << (load_from_data ? "data" : "file"));
  hipLibrary_t library = nullptr;
  auto image = LoadLibrary(&library, load_from_data);

  hipKernel_t reader_kernel = nullptr;
  HIP_CHECK(hipLibraryGetKernel(&reader_kernel, library, "read_d_var"));
  if (image.has_value()) {
    std::fill(image->begin(), image->end(), 0);
  }

  constexpr size_t size = 32;
  for (int device = 0; device < device_count; device++) {
    INFO("device: " << device);
    HIP_CHECK(hipSetDevice(device));

    void* global = nullptr;
    size_t global_bytes = 0;
    HIP_CHECK(hipLibraryGetGlobal(&global, &global_bytes, library, "d_var"));
    REQUIRE(global != nullptr);
    REQUIRE(global_bytes == sizeof(float) * size);

    std::vector<float> seeded(size);
    for (size_t i = 0; i < size; i++) {
      seeded[i] = static_cast<float>(device * size + i + 100);
    }
    HIP_CHECK(hipMemcpy(global, seeded.data(), global_bytes, hipMemcpyHostToDevice));

    hipFunction_t reader = nullptr;
    HIP_CHECK(hipKernelGetFunction(&reader, reader_kernel));
    LinearAllocGuard<float> output(LinearAllocs::hipMalloc, global_bytes);
    float* output_ptr = output.ptr();
    void* args[] = {&output_ptr};
    HIP_CHECK(hipModuleLaunchKernel(reader, 1, 1, 1, size, 1, 1, 0, nullptr, args, nullptr));
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> observed(size, 0);
    HIP_CHECK(hipMemcpy(observed.data(), output.ptr(), output.size_bytes(), hipMemcpyDeviceToHost));
    for (size_t i = 0; i < size; i++) {
      INFO("index: " << i);
      REQUIRE(observed[i] == seeded[i] + 1);
    }
  }

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipLibraryUnload(library));
}

// Set distinct values for two device modules, then change the current device and verify that the
// explicit dev argument still selects the value being queried.
HIP_TEST_CASE(Unit_hipKernelSetAttribute_Positive_CrossDevice) {
  int device_count = 0;
  HIP_CHECK(hipGetDeviceCount(&device_count));
  if (device_count < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  HIP_CHECK(hipSetDevice(0));
  hipLibrary_t library = nullptr;
  hipKernel_t kernel = nullptr;
  HIP_CHECK(hipLibraryLoadFromFile(&library, "library_code_load.code", nullptr, nullptr, 0, nullptr,
                                   nullptr, 0));
  HIP_CHECK(hipLibraryGetKernel(&kernel, library, "add_kernel"));

  constexpr int device_0_value = 1024;
  constexpr int device_1_value = 2048;
  HIP_CHECK(hipKernelSetAttribute(HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, device_0_value,
                                  kernel, 0));
  HIP_CHECK(hipKernelSetAttribute(HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, device_1_value,
                                  kernel, 1));

  HIP_CHECK(hipSetDevice(1));
  int observed = -1;
  HIP_CHECK(hipKernelGetAttribute(&observed, HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                  kernel, 0));
  REQUIRE(observed == device_0_value);
  HIP_CHECK(hipKernelGetAttribute(&observed, HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                  kernel, 1));
  REQUIRE(observed == device_1_value);

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipLibraryUnload(library));
}
