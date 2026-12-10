/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <resource_guards.hh>

#include <algorithm>
#include <atomic>
#include <fstream>
#include <thread>

#if HT_NVIDIA
#include <cuda_runtime_api.h>
#endif

namespace {
constexpr char kLibraryCodeObject[] = "library_code_load.code";

#if HT_NVIDIA && CUDA_VERSION >= CUDA_12080
__global__ void RegularKernelForAttributeTest(int* value) { *value = 1; }
#endif

// hipLibraryLoadData builds lazily, so the caller keeps this image alive through its first query.
std::vector<char> LoadLibrary(hipLibrary_t* library, bool load_from_data) {
  if (!load_from_data) {
    HIP_CHECK(hipLibraryLoadFromFile(library, kLibraryCodeObject, nullptr, nullptr, 0, nullptr,
                                     nullptr, 0));
    return {};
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
        hipErrorInvalidValue);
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

  SECTION("stale kernel") {
    HIP_CHECK(hipLibraryUnload(library));
    library = nullptr;
    HIP_CHECK_ERROR(hipKernelSetAttribute(HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 0,
                                          kernel, device_id),
                    hipErrorInvalidHandle);
  }

  if (library != nullptr) {
    HIP_CHECK(hipLibraryUnload(library));
  }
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
    HIP_CHECK_ERROR(hipKernelGetFunction(&function, nullptr), hipErrorInvalidValue);
  }

  SECTION("stale kernel") {
    HIP_CHECK(hipLibraryUnload(library));
    library = nullptr;
    hipFunction_t function = nullptr;
    HIP_CHECK_ERROR(hipKernelGetFunction(&function, kernel), hipErrorInvalidHandle);
  }

  if (library != nullptr) {
    HIP_CHECK(hipLibraryUnload(library));
  }
  HIP_CHECK(hipStreamDestroy(stream));
  (void)hipGetLastError();
}

#if HT_NVIDIA && CUDA_VERSION >= CUDA_12080
// CUkernel and cudaKernel_t are interchangeable, but CUfunction is a distinct handle type.
HIP_TEST_CASE(Unit_hipKernelApis_CudaKernelHandleSemantics) {
  CTX_CREATE();
  HIP_CHECK(hipSetDevice(0));

  hipModule_t module = nullptr;
  hipFunction_t function = nullptr;
  HIP_CHECK(hipModuleLoad(&module, kLibraryCodeObject));
  HIP_CHECK(hipModuleGetFunction(&function, module, "add_kernel"));
  const auto kernel = reinterpret_cast<hipKernel_t>(function);
  hipDevice_t device;
  HIP_CHECK(hipDeviceGet(&device, 0));

  int attribute_value = 0;
  HIP_CHECK_ERROR(
      hipKernelGetAttribute(&attribute_value, HIP_FUNC_ATTRIBUTE_BINARY_VERSION, kernel, device),
      hipErrorInvalidHandle);
  size_t param_offset = 0;
  size_t param_size = 0;
  HIP_CHECK_ERROR(hipKernelGetParamInfo(kernel, 0, &param_offset, &param_size),
                  hipErrorInvalidHandle);
  HIP_CHECK_ERROR(
      hipKernelSetAttribute(HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 0, kernel, device),
      hipErrorInvalidHandle);
  hipFunction_t resolved_function = nullptr;
  HIP_CHECK_ERROR(hipKernelGetFunction(&resolved_function, kernel), hipErrorInvalidHandle);
  HIP_CHECK_ERROR(hipKernelSetCacheConfig(kernel, hipFuncCachePreferNone, device),
                  hipErrorInvalidResourceHandle);
  HIP_CHECK_ERROR(
      hipKernelSetAttributeForDevice(kernel, hipFuncAttributeMaxDynamicSharedMemorySize, 0, device),
      hipErrorInvalidDeviceFunction);

  cudaKernel_t cuda_kernel = nullptr;
  REQUIRE(cudaGetKernel(&cuda_kernel, RegularKernelForAttributeTest) == cudaSuccess);
  const auto regular_kernel = reinterpret_cast<hipKernel_t>(cuda_kernel);
  HIP_CHECK(hipKernelGetAttribute(&attribute_value, HIP_FUNC_ATTRIBUTE_BINARY_VERSION,
                                  regular_kernel, device));
  HIP_CHECK(hipKernelGetParamInfo(regular_kernel, 0, &param_offset, &param_size));
  HIP_CHECK(hipKernelSetAttribute(HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 0,
                                  regular_kernel, device));
  HIP_CHECK(hipKernelGetFunction(&resolved_function, regular_kernel));
  HIP_CHECK(hipKernelSetCacheConfig(regular_kernel, hipFuncCachePreferNone, device));
  HIP_CHECK(hipKernelSetAttributeForDevice(regular_kernel,
                                           hipFuncAttributeMaxDynamicSharedMemorySize, 0, device));

  HIP_CHECK(hipModuleUnload(module));
  (void)hipGetLastError();
  CTX_DESTROY();
}
#endif

// ROCM-34390: hipKernelGetFunction used to cast the hipKernel_t straight through, which names the
// amd::Kernel of the device the library was first built on, so launching the handle on any other
// device failed validation with hipErrorInvalidDevice and a library could not be loaded once and
// reused across GPUs. Unlike Unit_hipKernelSetAttributeForDevice_Positive_CrossDevice, this
// launches on each device instead of only reading attributes back.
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
  std::fill(image.begin(), image.end(), 0);

  hipModule_t module = nullptr;
  HIP_CHECK(hipLibraryGetModule(&module, library));
  REQUIRE(module != nullptr);
  hipFunction_t module_function = nullptr;
  HIP_CHECK(hipModuleGetFunction(&module_function, module, "add_kernel"));

  for (int device = 0; device < device_count; device++) {
    INFO("device: " << device);
    HIP_CHECK(hipSetDevice(device));

    hipKernel_t current_kernel = nullptr;
    HIP_CHECK(hipLibraryGetKernel(&current_kernel, library, "add_kernel"));
    REQUIRE(current_kernel == kernel);

    hipFunction_t function = nullptr;
    HIP_CHECK(hipKernelGetFunction(&function, kernel));
    REQUIRE(function != nullptr);

    hipFunction_t function_from_module = nullptr;
    HIP_CHECK(hipModuleGetFunction(&function_from_module, module, "add_kernel"));
    REQUIRE(function_from_module == module_function);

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

  HIP_CHECK(hipSetDevice(1));
  hipModule_t module_again = nullptr;
  HIP_CHECK(hipLibraryGetModule(&module_again, library));
  REQUIRE(module_again == module);

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipLibraryUnload(library));
}

HIP_TEST_CASE(Unit_hipLibraryGetModule_Positive_CrossDevice) {
  if (HipTest::getDeviceCount() < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  HIP_CHECK(hipSetDevice(1));
  hipLibrary_t library = nullptr;
  auto image = LoadLibrary(&library, GENERATE(false, true));

  hipModule_t original = nullptr;
  HIP_CHECK(hipLibraryGetModule(&original, library));
  std::fill(image.begin(), image.end(), 0);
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

  hipDeviceptr_t current_global = 0;
  HIP_CHECK(hipModuleGetGlobal(&current_global, nullptr, current, "d_var"));
  void* library_global = nullptr;
  HIP_CHECK(hipLibraryGetGlobal(&library_global, nullptr, library, "d_var"));
  REQUIRE(reinterpret_cast<void*>(current_global) == library_global);
  REQUIRE(current_global != original_global);
  hipDeviceptr_t original_global_again = 0;
  HIP_CHECK(hipModuleGetGlobal(&original_global_again, nullptr, original, "d_var"));
  REQUIRE(original_global_again == original_global);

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
  HIP_CHECK_ERROR(hipModuleUnload(original), hipErrorNotPermitted);
  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK_ERROR(hipModuleUnload(current), hipErrorNotPermitted);
  HIP_CHECK(hipLibraryUnload(library));
  (void)hipGetLastError();
}

HIP_TEST_CASE(Unit_hipLibraryKernel_RuntimeOccupancyAndFunctionApis) {
  HIP_CHECK(hipSetDevice(0));
  hipLibrary_t library = nullptr;
  LoadLibrary(&library, false);
  hipKernel_t kernel = nullptr;
  HIP_CHECK(hipLibraryGetKernel(&kernel, library, "read_d_var"));
  const auto handle = reinterpret_cast<const void*>(kernel);

  SECTION("runtime occupancy") {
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
  }
  SECTION("runtime function APIs") {
    hipFuncAttributes attributes{};
    HIP_CHECK(hipFuncGetAttributes(&attributes, handle));
    REQUIRE(attributes.maxThreadsPerBlock > 0);
    REQUIRE(attributes.binaryVersion > 0);

    HIP_CHECK(hipFuncSetAttribute(handle, hipFuncAttributeMaxDynamicSharedMemorySize, 0));
    HIP_CHECK(
        hipKernelSetAttribute(HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 1, kernel, 0));
    HIP_CHECK(hipFuncGetAttributes(&attributes, handle));
    REQUIRE(attributes.maxDynamicSharedSizeBytes == 0);

    int attribute = 0;
    HIP_CHECK_ERROR(
        hipFuncGetAttribute(&attribute, HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            reinterpret_cast<hipFunction_t>(kernel)),
        hipErrorInvalidResourceHandle);
    HIP_CHECK_ERROR(hipFuncSetCacheConfig(handle, hipFuncCachePreferNone),
                    hipErrorInvalidDeviceFunction);
  }
  SECTION("stale runtime occupancy kernel") {
    HIP_CHECK(hipLibraryUnload(library));
    library = nullptr;
    int blocks = 0;
    HIP_CHECK_ERROR(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, handle, 1, 0),
                    hipErrorInvalidDeviceFunction);
  }

  if (library != nullptr) {
    HIP_CHECK(hipLibraryUnload(library));
  }
}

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
  HIP_CHECK_ERROR(hipLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel), dim3(1),
                                             dim3(1), args, 0, stream.stream()),
                  hipErrorInvalidDeviceFunction);
}

HIP_TEST_CASE(Unit_hipLibraryKernel_RuntimeMultiDeviceCooperativeLaunch) {
  constexpr int kDevices = 2;
  if (HipTest::getDeviceCount() < kDevices) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }
  for (int device = 0; device < kDevices; ++device) {
    int supported = 0;
    HIP_CHECK(
        hipDeviceGetAttribute(&supported, hipDeviceAttributeCooperativeMultiDeviceLaunch, device));
    if (!supported) {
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
  std::vector<std::vector<void*>> launch_args(kDevices, std::vector<void*>(1));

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
}

HIP_TEST_CASE(Unit_hipLibraryKernel_CastAcrossDevices) {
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
  hipGraph_t graph = nullptr;

  SECTION("module launch") {
    // A concrete function remains bound to the context where it was resolved.
    REQUIRE(hipModuleLaunchKernel(original_function, 1, 1, 1, 1, 1, 1, 0, stream.stream(), args,
                                  nullptr) != hipSuccess);
    (void)hipGetLastError();
    HIP_CHECK(hipModuleLaunchKernel(handle, 1, 1, 1, 1, 1, 1, 0, stream.stream(), args, nullptr));
  }
  SECTION("runtime launch") {
    HIP_CHECK(hipLaunchKernel(handle, dim3(1), dim3(1), args, 0, stream.stream()));
  }
  SECTION("per-thread stream on a new thread") {
    std::thread launch([&] {
      HIP_CHECK_THREAD(hipSetDevice(0));
      HIP_CHECK_THREAD(
          hipModuleLaunchKernel(handle, 1, 1, 1, 1, 1, 1, 0, hipStreamPerThread, args, nullptr));
      HIP_CHECK_THREAD(hipStreamSynchronize(hipStreamPerThread));
    });
    launch.join();
    HIP_CHECK_THREAD_FINALIZE();
  }
  SECTION("graph node") {
    HIP_CHECK(hipGraphCreate(&graph, 0));
    hipKernelNodeParams params{};
    params.func = handle;
    params.gridDim = dim3(1);
    params.blockDim = dim3(1);
    params.kernelParams = args;
    hipGraphNode_t node = nullptr;
    HIP_CHECK(hipGraphAddKernelNode(&node, graph, nullptr, 0, &params));
  }
  SECTION("stream capture") {
    HIP_CHECK(hipStreamBeginCapture(stream.stream(), hipStreamCaptureModeThreadLocal));
    // A cast library kernel follows the stream's device even after a device switch.
    HIP_CHECK(hipSetDevice(1));
    const auto status =
        hipModuleLaunchKernel(handle, 1, 1, 1, 1, 1, 1, 0, stream.stream(), args, nullptr);
    HIP_CHECK(hipSetDevice(0));
    HIP_CHECK(status);
    HIP_CHECK(hipStreamEndCapture(stream.stream(), &graph));
    REQUIRE(graph != nullptr);
  }

  hipGraphExec_t exec = nullptr;
  if (graph != nullptr) {
    HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP_CHECK(hipGraphLaunch(exec, stream.stream()));
  }
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  if (graph != nullptr) {
    HIP_CHECK(hipGraphExecDestroy(exec));
    HIP_CHECK(hipGraphDestroy(graph));
  }

  float result = 0;
  HIP_CHECK(hipMemcpy(&result, out, sizeof(result), hipMemcpyDeviceToHost));
  REQUIRE(result == 1.0f);
  HIP_CHECK(hipLibraryUnload(library));
}

HIP_TEST_CASE(Unit_hipKernelGetFunction_Positive_ConcurrentCrossDeviceFirstUse) {
  int device_count = 0;
  HIP_CHECK(hipGetDeviceCount(&device_count));
  if (device_count < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  HIP_CHECK(hipSetDevice(1));
  const bool load_from_data = GENERATE(false, true);
  INFO("load method: " << (load_from_data ? "data" : "file"));
  hipLibrary_t library = nullptr;
  auto image = LoadLibrary(&library, load_from_data);

  hipKernel_t kernel = nullptr;
  HIP_CHECK(hipLibraryGetKernel(&kernel, library, "add_kernel"));
  std::fill(image.begin(), image.end(), 0);

  constexpr size_t thread_count = 8;
  std::atomic<size_t> start_gate{0};
  std::vector<hipFunction_t> functions(thread_count, nullptr);
  std::vector<std::thread> threads;
  threads.reserve(thread_count);
  for (size_t i = 0; i < thread_count; ++i) {
    threads.emplace_back([&, i] {
      const auto status = hipSetDevice(0);
      start_gate.fetch_add(1, std::memory_order_release);
      while (start_gate.load(std::memory_order_acquire) < thread_count) {
        std::this_thread::yield();
      }
      HIP_CHECK_THREAD(status);
      HIP_CHECK_THREAD(hipKernelGetFunction(&functions[i], kernel));
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  HIP_CHECK_THREAD_FINALIZE();

  REQUIRE(functions[0] != nullptr);
  for (const auto function : functions) {
    REQUIRE(function == functions[0]);
  }

  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipLibraryUnload(library));
}

// ROCM-34390: Each device module must bind its managed symbols to the library's shared allocations.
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
  std::fill(image.begin(), image.end(), 0);

  constexpr size_t size = 32;
  void* managed_ptr = nullptr;
  size_t managed_bytes = 0;
  HIP_CHECK(hipLibraryGetManaged(&managed_ptr, &managed_bytes, library, "m_var"));
  REQUIRE(managed_ptr != nullptr);
  REQUIRE(managed_bytes == sizeof(float) * size);

  for (int device = 0; device < device_count; device++) {
    INFO("device: " << device);
    HIP_CHECK(hipSetDevice(device));

    hipFunction_t writer = nullptr;
    hipFunction_t reader = nullptr;
    HIP_CHECK(hipKernelGetFunction(&writer, writer_kernel));
    HIP_CHECK(hipKernelGetFunction(&reader, reader_kernel));

    LinearAllocGuard<float> output(LinearAllocs::hipMalloc, sizeof(float) * size);
    HIP_CHECK(hipMemset(output.ptr(), 0, output.size_bytes()));

    std::vector<float> seeded(size);
    for (size_t i = 0; i < size; i++) {
      seeded[i] = static_cast<float>(device * size + i + 100);
    }
    HIP_CHECK(hipMemcpy(managed_ptr, seeded.data(), managed_bytes, hipMemcpyHostToDevice));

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

// Ordinary globals belong to a device module, so global and function lookup must select the same
// per-device code object.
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
  std::fill(image.begin(), image.end(), 0);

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

// ROCM-34390: hipKernelSetAttribute bounds-checked dev against the current hip::Device's own
// amd::Device list, which always holds exactly one entry, so every dev other than 0 was rejected
// with hipErrorInvalidDevice regardless of how many GPUs were present. It also indexed that list
// with dev, reaching the current device rather than the requested one.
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

  // The current device must not influence which device the attribute lands on.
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
