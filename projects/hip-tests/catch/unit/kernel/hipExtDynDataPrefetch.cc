/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip_test_kernels.hh>

// Simple DAXPY kernel: out[i] = A[i] + alpha * B[i]
__global__ void daxpyKernel(const float* A, const float* B, float* out,
                            float alpha, int N) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < N) {
    out[tid] = A[tid] + alpha * B[tid];
  }
}

static hipLaunchAttribute makeDynDataPrefetchAttr(
    const hipExtDynDataPrefetchConfig* prefetchConfig) {
  hipLaunchAttribute attr;
  memset(&attr, 0, sizeof(attr));
  attr.id = hipLaunchAttributeExtDynDataPrefetch;
  attr.val.dynDataPrefetch = prefetchConfig;
  return attr;
}

/**
 * @addtogroup hipExtDynDataPrefetch hipExtDynDataPrefetch
 * @{
 * @ingroup KernelTest
 * Test the hipLaunchAttributeExtDynDataPrefetch launch attribute.
 */

/**
 * Test Description
 * ------------------------
 * Negative tests for hipLaunchAttributeExtDynDataPrefetch validation.
 *
 * Test source
 * ------------------------
 *    - catch/unit/kernel/hipExtDynDataPrefetch.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.5
 */
HIP_TEST_CASE(Unit_hipExtDynDataPrefetch_NegativeTests) {
  constexpr int N = 1024;
  float* d_A = nullptr;
  HIP_CHECK(hipMalloc(&d_A, N * sizeof(float)));

  int maxRegions = 0;
  HIP_CHECK(hipDeviceGetAttribute(&maxRegions, hipDeviceAttributeMaxDynDataPrefetchRegions, 0));

  auto makeConfig = [](hipLaunchAttribute* attr, int numAttrs) {
    hipLaunchConfig_t cfg = {};
    cfg.gridDim  = dim3{4, 1, 1};
    cfg.blockDim = dim3{256, 1, 1};
    cfg.dynamicSmemBytes = 0;
    cfg.stream   = 0;
    cfg.attrs    = attr;
    cfg.numAttrs = numAttrs;
    return cfg;
  };

  // On devices without prefetch support (maxRegions == 0), all attempts to use
  // the attribute return hipErrorNotSupported regardless of other parameters.
  hipError_t unsupportedOrInvalid =
      (maxRegions == 0) ? hipErrorNotSupported : hipErrorInvalidValue;

  SECTION("device query returns non-negative max regions") {
    REQUIRE(maxRegions >= 0);
  }

  SECTION("numRegions == 0 returns error") {
    hipExtDynDataPrefetchRegion region = {};
    region.address = d_A;
    region.width   = 256;
    region.height  = 1;
    region.stride  = 256;

    hipExtDynDataPrefetchConfig prefetchConfig = {};
    prefetchConfig.numRegions = 0;
    prefetchConfig.temporal   = hipExtDynDataPrefetchTemporalRegular;
    prefetchConfig.regions[0] = region;
    hipLaunchAttribute attr = makeDynDataPrefetchAttr(&prefetchConfig);

    auto cfg = makeConfig(&attr, 1);
    void* args[] = {&d_A, &d_A, &d_A, nullptr, nullptr};
    HIP_CHECK_ERROR(hipLaunchKernelExC(&cfg, reinterpret_cast<void*>(daxpyKernel), args),
                    unsupportedOrInvalid);
  }

  SECTION("numRegions > device max returns error") {
    hipExtDynDataPrefetchRegion region = {};
    region.address = d_A;
    region.width   = 256;
    region.height  = 1;
    region.stride  = 256;

    hipExtDynDataPrefetchConfig prefetchConfig = {};
    prefetchConfig.numRegions = static_cast<unsigned int>(maxRegions) + 1;
    prefetchConfig.temporal   = hipExtDynDataPrefetchTemporalRegular;
    prefetchConfig.regions[0] = region;
    hipLaunchAttribute attr = makeDynDataPrefetchAttr(&prefetchConfig);

    auto cfg = makeConfig(&attr, 1);
    void* args[] = {&d_A, &d_A, &d_A, nullptr, nullptr};
    HIP_CHECK_ERROR(hipLaunchKernelExC(&cfg, reinterpret_cast<void*>(daxpyKernel), args),
                    unsupportedOrInvalid);
  }

  SECTION("null address in first region returns error") {
    hipExtDynDataPrefetchConfig prefetchConfig = {};
    prefetchConfig.numRegions = 1;
    prefetchConfig.temporal   = hipExtDynDataPrefetchTemporalRegular;
    // regions[0].address is 0 (null) from memset
    hipLaunchAttribute attr = makeDynDataPrefetchAttr(&prefetchConfig);

    auto cfg = makeConfig(&attr, 1);
    void* args[] = {&d_A, &d_A, &d_A, nullptr, nullptr};
    HIP_CHECK_ERROR(hipLaunchKernelExC(&cfg, reinterpret_cast<void*>(daxpyKernel), args),
                    unsupportedOrInvalid);
  }

  SECTION("null address in region returns error") {
    hipExtDynDataPrefetchRegion region = {};
    region.address = nullptr;
    region.width   = 256;
    region.height  = 1;
    region.stride  = 256;

    hipExtDynDataPrefetchConfig prefetchConfig = {};
    prefetchConfig.numRegions = 1;
    prefetchConfig.temporal   = hipExtDynDataPrefetchTemporalRegular;
    prefetchConfig.regions[0] = region;
    hipLaunchAttribute attr = makeDynDataPrefetchAttr(&prefetchConfig);

    auto cfg = makeConfig(&attr, 1);
    void* args[] = {&d_A, &d_A, &d_A, nullptr, nullptr};
    HIP_CHECK_ERROR(hipLaunchKernelExC(&cfg, reinterpret_cast<void*>(daxpyKernel), args),
                    unsupportedOrInvalid);
  }

  SECTION("unaligned address returns error") {
    hipExtDynDataPrefetchRegion region = {};
    region.address = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(d_A) + 1);
    region.width   = 256;
    region.height  = 1;
    region.stride  = 256;

    hipExtDynDataPrefetchConfig prefetchConfig = {};
    prefetchConfig.numRegions = 1;
    prefetchConfig.temporal   = hipExtDynDataPrefetchTemporalRegular;
    prefetchConfig.regions[0] = region;
    hipLaunchAttribute attr = makeDynDataPrefetchAttr(&prefetchConfig);

    auto cfg = makeConfig(&attr, 1);
    void* args[] = {&d_A, &d_A, &d_A, nullptr, nullptr};
    HIP_CHECK_ERROR(hipLaunchKernelExC(&cfg, reinterpret_cast<void*>(daxpyKernel), args),
                    unsupportedOrInvalid);
  }

  SECTION("width == 0 returns error") {
    hipExtDynDataPrefetchRegion region = {};
    region.address = d_A;
    region.width   = 0;
    region.height  = 1;
    region.stride  = 256;

    hipExtDynDataPrefetchConfig prefetchConfig = {};
    prefetchConfig.numRegions = 1;
    prefetchConfig.temporal   = hipExtDynDataPrefetchTemporalRegular;
    prefetchConfig.regions[0] = region;
    hipLaunchAttribute attr = makeDynDataPrefetchAttr(&prefetchConfig);

    auto cfg = makeConfig(&attr, 1);
    void* args[] = {&d_A, &d_A, &d_A, nullptr, nullptr};
    HIP_CHECK_ERROR(hipLaunchKernelExC(&cfg, reinterpret_cast<void*>(daxpyKernel), args),
                    unsupportedOrInvalid);
  }

  SECTION("width not a multiple of 256 returns error") {
    hipExtDynDataPrefetchRegion region = {};
    region.address = d_A;
    region.width   = 300;
    region.height  = 1;
    region.stride  = 300;

    hipExtDynDataPrefetchConfig prefetchConfig = {};
    prefetchConfig.numRegions = 1;
    prefetchConfig.temporal   = hipExtDynDataPrefetchTemporalRegular;
    prefetchConfig.regions[0] = region;
    hipLaunchAttribute attr = makeDynDataPrefetchAttr(&prefetchConfig);

    auto cfg = makeConfig(&attr, 1);
    void* args[] = {&d_A, &d_A, &d_A, nullptr, nullptr};
    HIP_CHECK_ERROR(hipLaunchKernelExC(&cfg, reinterpret_cast<void*>(daxpyKernel), args),
                    unsupportedOrInvalid);
  }

  SECTION("height == 0 returns error") {
    hipExtDynDataPrefetchRegion region = {};
    region.address = d_A;
    region.width   = 256;
    region.height  = 0;
    region.stride  = 256;

    hipExtDynDataPrefetchConfig prefetchConfig = {};
    prefetchConfig.numRegions = 1;
    prefetchConfig.temporal   = hipExtDynDataPrefetchTemporalRegular;
    prefetchConfig.regions[0] = region;
    hipLaunchAttribute attr = makeDynDataPrefetchAttr(&prefetchConfig);

    auto cfg = makeConfig(&attr, 1);
    void* args[] = {&d_A, &d_A, &d_A, nullptr, nullptr};
    HIP_CHECK_ERROR(hipLaunchKernelExC(&cfg, reinterpret_cast<void*>(daxpyKernel), args),
                    unsupportedOrInvalid);
  }

  HIP_CHECK(hipFree(d_A));
}

/**
 * Test Description
 * ------------------------
 * Functional test: launch a DAXPY kernel with L2 prefetch of both input
 * buffers via hipLaunchAttributeExtDynDataPrefetch and verify correctness.
 * Devices without dynamic data prefetch support skip this test.
 *
 * Test source
 * ------------------------
 *    - catch/unit/kernel/hipExtDynDataPrefetch.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.5
 */
HIP_TEST_CASE(Unit_hipExtDynDataPrefetch_FunctionalDaxpy) {
  int maxRegions = 0;
  HIP_CHECK(hipDeviceGetAttribute(&maxRegions, hipDeviceAttributeMaxDynDataPrefetchRegions, 0));
  if (maxRegions < 2) {
    HIP_SKIP_TEST("Device does not support >= 2 prefetch regions");
    return;
  }

  constexpr int N = 4096;
  constexpr float alpha = 2.0f;

  size_t bytes = N * sizeof(float);
  float* d_A = nullptr;
  float* d_B = nullptr;
  float* d_C = nullptr;
  HIP_CHECK(hipMalloc(&d_A, bytes));
  HIP_CHECK(hipMalloc(&d_B, bytes));
  HIP_CHECK(hipMalloc(&d_C, bytes));

  std::vector<float> h_A(N), h_B(N), h_C(N);
  for (int i = 0; i < N; ++i) {
    h_A[i] = static_cast<float>(i);
    h_B[i] = static_cast<float>(i * 0.5f);
  }
  HIP_CHECK(hipMemcpy(d_A, h_A.data(), bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_B, h_B.data(), bytes, hipMemcpyHostToDevice));

  size_t width = (bytes / 256) * 256;

  hipExtDynDataPrefetchRegion regions[2] = {};
  regions[0].address = d_A;
  regions[0].width   = width;
  regions[0].height  = 1;
  regions[0].stride  = width;

  regions[1].address = d_B;
  regions[1].width   = width;
  regions[1].height  = 1;
  regions[1].stride  = width;

  hipExtDynDataPrefetchConfig prefetchConfig = {};
  prefetchConfig.numRegions = 2;
  prefetchConfig.temporal   = hipExtDynDataPrefetchTemporalRegular;
  prefetchConfig.regions[0] = regions[0];
  prefetchConfig.regions[1] = regions[1];
  hipLaunchAttribute attr = makeDynDataPrefetchAttr(&prefetchConfig);

  hipLaunchConfig_t config = {};
  constexpr int blockSize = 256;
  config.gridDim  = dim3{(N + blockSize - 1) / blockSize, 1, 1};
  config.blockDim = dim3{blockSize, 1, 1};
  config.dynamicSmemBytes = 0;
  config.stream   = 0;
  config.attrs    = &attr;
  config.numAttrs = 1;

  int n = N;
  void* args[] = {&d_A, &d_B, &d_C, const_cast<float*>(&alpha), &n};
  HIP_CHECK(hipLaunchKernelExC(&config, reinterpret_cast<void*>(daxpyKernel), args));
  HIP_CHECK(hipDeviceSynchronize());

  HIP_CHECK(hipMemcpy(h_C.data(), d_C, bytes, hipMemcpyDeviceToHost));

  for (int i = 0; i < N; ++i) {
    float expected = h_A[i] + alpha * h_B[i];
    REQUIRE(h_C[i] == Catch::Approx(expected).epsilon(1e-5f));
  }

  HIP_CHECK(hipFree(d_A));
  HIP_CHECK(hipFree(d_B));
  HIP_CHECK(hipFree(d_C));
}

/**
 * Test Description
 * ------------------------
 * Functional test: launch a kernel with a single prefetch region.
 *
 * Test source
 * ------------------------
 *    - catch/unit/kernel/hipExtDynDataPrefetch.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.5
 */
HIP_TEST_CASE(Unit_hipExtDynDataPrefetch_SingleRegion) {
  int maxRegions = 0;
  HIP_CHECK(hipDeviceGetAttribute(&maxRegions, hipDeviceAttributeMaxDynDataPrefetchRegions, 0));
  if (maxRegions < 1) {
    HIP_SKIP_TEST("Device does not support prefetch regions");
    return;
  }

  constexpr int N = 1024;
  constexpr float alpha = 1.0f;
  size_t bytes = N * sizeof(float);

  float* d_A = nullptr;
  float* d_B = nullptr;
  float* d_C = nullptr;
  HIP_CHECK(hipMalloc(&d_A, bytes));
  HIP_CHECK(hipMalloc(&d_B, bytes));
  HIP_CHECK(hipMalloc(&d_C, bytes));

  std::vector<float> h_A(N, 1.0f), h_B(N, 2.0f), h_C(N);
  HIP_CHECK(hipMemcpy(d_A, h_A.data(), bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_B, h_B.data(), bytes, hipMemcpyHostToDevice));

  size_t width = (bytes / 256) * 256;

  hipExtDynDataPrefetchRegion region = {};
  region.address  = d_A;
  region.width    = width;
  region.height   = 1;
  region.stride   = width;

  hipExtDynDataPrefetchConfig prefetchConfig = {};
  prefetchConfig.numRegions = 1;
  prefetchConfig.temporal   = hipExtDynDataPrefetchTemporalRegular;
  prefetchConfig.regions[0] = region;
  hipLaunchAttribute attr = makeDynDataPrefetchAttr(&prefetchConfig);

  hipLaunchConfig_t config = {};
  constexpr int blockSize = 256;
  config.gridDim  = dim3{(N + blockSize - 1) / blockSize, 1, 1};
  config.blockDim = dim3{blockSize, 1, 1};
  config.dynamicSmemBytes = 0;
  config.stream   = 0;
  config.attrs    = &attr;
  config.numAttrs = 1;

  int n = N;
  void* args[] = {&d_A, &d_B, &d_C, const_cast<float*>(&alpha), &n};
  HIP_CHECK(hipLaunchKernelExC(&config, reinterpret_cast<void*>(daxpyKernel), args));
  HIP_CHECK(hipDeviceSynchronize());

  HIP_CHECK(hipMemcpy(h_C.data(), d_C, bytes, hipMemcpyDeviceToHost));

  for (int i = 0; i < N; ++i) {
    float expected = 1.0f + alpha * 2.0f;
    REQUIRE(h_C[i] == Catch::Approx(expected).epsilon(1e-5f));
  }

  HIP_CHECK(hipFree(d_A));
  HIP_CHECK(hipFree(d_B));
  HIP_CHECK(hipFree(d_C));
}

/**
 * Test Description
 * ------------------------
 * Test all temporal hint combinations via hipLaunchAttributeExtDynDataPrefetch.
 *
 * Test source
 * ------------------------
 *    - catch/unit/kernel/hipExtDynDataPrefetch.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.5
 */
HIP_TEST_CASE(Unit_hipExtDynDataPrefetch_TemporalHints) {
  int maxRegions = 0;
  HIP_CHECK(hipDeviceGetAttribute(&maxRegions, hipDeviceAttributeMaxDynDataPrefetchRegions, 0));
  if (maxRegions < 1) {
    HIP_SKIP_TEST("Device does not support prefetch regions");
    return;
  }

  constexpr int N = 256;
  constexpr float alpha = 1.0f;
  size_t bytes = N * sizeof(float);

  float* d_A = nullptr;
  float* d_B = nullptr;
  float* d_C = nullptr;
  HIP_CHECK(hipMalloc(&d_A, bytes));
  HIP_CHECK(hipMalloc(&d_B, bytes));
  HIP_CHECK(hipMalloc(&d_C, bytes));

  std::vector<float> h_A(N, 3.0f), h_B(N, 4.0f), h_C(N);
  HIP_CHECK(hipMemcpy(d_A, h_A.data(), bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_B, h_B.data(), bytes, hipMemcpyHostToDevice));

  auto temporal = GENERATE(hipExtDynDataPrefetchTemporalRegular,
                           hipExtDynDataPrefetchTemporalHigh);

  size_t width = (bytes / 256) * 256;

  hipExtDynDataPrefetchRegion region = {};
  region.address = d_A;
  region.width   = width;
  region.height  = 1;
  region.stride  = width;

  hipExtDynDataPrefetchConfig prefetchConfig = {};
  prefetchConfig.numRegions = 1;
  prefetchConfig.temporal   = temporal;
  prefetchConfig.regions[0] = region;
  hipLaunchAttribute attr = makeDynDataPrefetchAttr(&prefetchConfig);

  hipLaunchConfig_t config = {};
  config.gridDim  = dim3{1, 1, 1};
  config.blockDim = dim3{(unsigned)N, 1, 1};
  config.dynamicSmemBytes = 0;
  config.stream   = 0;
  config.attrs    = &attr;
  config.numAttrs = 1;

  int n = N;
  void* args[] = {&d_A, &d_B, &d_C, const_cast<float*>(&alpha), &n};
  HIP_CHECK(hipLaunchKernelExC(&config, reinterpret_cast<void*>(daxpyKernel), args));
  HIP_CHECK(hipDeviceSynchronize());

  HIP_CHECK(hipMemcpy(h_C.data(), d_C, bytes, hipMemcpyDeviceToHost));
  for (int i = 0; i < N; ++i) {
    REQUIRE(h_C[i] == Catch::Approx(3.0f + alpha * 4.0f).epsilon(1e-5f));
  }

  HIP_CHECK(hipFree(d_A));
  HIP_CHECK(hipFree(d_B));
  HIP_CHECK(hipFree(d_C));
}

#include <hip_test_aqllog.hh>
#include <resource_guards.hh>
#include <utils.hh>

#include <algorithm>
#include <cstdlib>
#include <iterator>
#include <optional>
#include <set>
#include <sstream>
#include <string>

namespace {

namespace aqllog = hip::aqllog;

constexpr char kAqlChildTest[] = "Unit_hipExtDynDataPrefetch_AqlLog_ChildWorkload";
// Workgroup sizes that identify this test's dispatches in the AQL trace.
constexpr uint32_t kStreamWorkgroup = 96;
// A stream launch prefetching half the region: the reference for the second graph launch.
constexpr uint32_t kStreamHalfRegionWorkgroup = 95;
// The two graph launches prefetch different regions (full, half), so a replay pointing at the
// other launch's descriptor is caught.
constexpr uint32_t kGraphWorkgroups[] = {97, 98};
constexpr uint32_t kGraphHalfRegionWorkgroup = 98;
constexpr int kGraphLaunches = 3;
// hipGraphExecUpdate drops the prefetch of one node and adds it to another.
constexpr uint32_t kUpdateRemovesWorkgroup = 99;
constexpr uint32_t kUpdateAddsWorkgroup = 100;
// A fork: after the producer, the consumer runs on a second stream beside a peer on the
// first, and an update adds the prefetch to the consumer.
constexpr uint32_t kForkProducerWorkgroup = 101;
constexpr uint32_t kForkConsumerWorkgroup = 102;
constexpr uint32_t kForkPeerWorkgroup = 103;
// The peer may run alongside the consumer, so it writes its own part of the output.
constexpr size_t kForkPeerOutOffset = 1024;
// amd_format of an ext kernel dispatch that carries a launch descriptor
// (HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH_LD).
constexpr int kDispatchWithLaunchDescriptor = 4;

__global__ void prefetchedReadKernel(const uint32_t* in, uint32_t* out) {
  out[threadIdx.x] = in[threadIdx.x] + 1;
}

// One launch of |workgroup| threads on |stream|, prefetching |regionBytes| of |in| when
// |prefetch| is set.
void launchWithPrefetch(hipStream_t stream, uint32_t workgroup, const uint32_t* in,
                        uint32_t* out, size_t regionBytes, bool prefetch = true) {
  hipExtDynDataPrefetchConfig prefetchConfig = {};
  prefetchConfig.numRegions = 1;
  prefetchConfig.temporal = hipExtDynDataPrefetchTemporalRegular;
  prefetchConfig.regions[0].address = const_cast<uint32_t*>(in);
  prefetchConfig.regions[0].width = regionBytes;
  prefetchConfig.regions[0].height = 1;
  prefetchConfig.regions[0].stride = regionBytes;
  hipLaunchAttribute attr = makeDynDataPrefetchAttr(&prefetchConfig);

  hipLaunchConfig_t config = {};
  config.gridDim = dim3{1, 1, 1};
  config.blockDim = dim3{workgroup, 1, 1};
  config.stream = stream;
  config.attrs = prefetch ? &attr : nullptr;
  config.numAttrs = prefetch ? 1 : 0;
  void* args[] = {&in, &out};
  HIP_CHECK(hipLaunchKernelExC(&config, reinterpret_cast<void*>(prefetchedReadKernel), args));
}

// The value printed after "launch_descriptor=" on a format-4 dispatch line, or nullopt.
std::optional<uint64_t> LaunchDescriptorPointer(const std::string& line) {
  constexpr char kKey[] = "launch_descriptor=";
  const size_t pos = line.find(kKey);
  if (pos == std::string::npos) {
    return std::nullopt;
  }
  return std::strtoull(line.c_str() + pos + sizeof(kKey) - 1, nullptr, 16);
}

// Captures a single launch of |workgroup| threads on |stream| into a new graph.
hipGraph_t captureLaunch(hipStream_t stream, uint32_t workgroup, const uint32_t* in,
                         uint32_t* out, size_t regionBytes, bool prefetch) {
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
  launchWithPrefetch(stream, workgroup, in, out, regionBytes, prefetch);
  HIP_CHECK(hipStreamEndCapture(stream, &graph));
  return graph;
}

// Launches a graph of one |workgroup| launch, then updates it in place to the same launch
// with |prefetch| flipped and launches it again.
void launchAndUpdatePrefetch(hipStream_t stream, uint32_t workgroup, const uint32_t* in,
                             uint32_t* out, size_t regionBytes, bool prefetch) {
  hipGraph_t graph = captureLaunch(stream, workgroup, in, out, regionBytes, prefetch);
  hipGraphExec_t graphExec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(graphExec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));

  hipGraph_t updated = captureLaunch(stream, workgroup, in, out, regionBytes, !prefetch);
  hipGraphNode_t errorNode = nullptr;
  hipGraphExecUpdateResult result = hipGraphExecUpdateError;
  HIP_CHECK(hipGraphExecUpdate(graphExec, updated, &errorNode, &result));
  REQUIRE(result == hipGraphExecUpdateSuccess);
  HIP_CHECK(hipGraphLaunch(graphExec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));

  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipGraphDestroy(updated));
  HIP_CHECK(hipGraphDestroy(graph));
}

// Captures the producer on |stream|, then the peer on |stream| and the consumer on |side|,
// joined back.
hipGraph_t captureFork(hipStream_t stream, hipStream_t side, hipEvent_t fork, hipEvent_t join,
                       const uint32_t* in, uint32_t* out, size_t regionBytes,
                       int* release, long long timeoutTicks, bool consumerPrefetch) {
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
  hipLaunchKernelGGL(WaitForHostReleaseWithTimeout, dim3(1), dim3(kForkProducerWorkgroup), 0,
                     stream, release, timeoutTicks);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipEventRecord(fork, stream));
  HIP_CHECK(hipStreamWaitEvent(side, fork, 0));
  launchWithPrefetch(stream, kForkPeerWorkgroup, in, out + kForkPeerOutOffset, regionBytes,
                     false);
  launchWithPrefetch(side, kForkConsumerWorkgroup, in, out, regionBytes, consumerPrefetch);
  HIP_CHECK(hipEventRecord(join, side));
  HIP_CHECK(hipStreamWaitEvent(stream, join, 0));
  HIP_CHECK(hipStreamEndCapture(stream, &graph));
  return graph;
}

// Launches the fork without prefetch, updates the consumer to prefetch and launches again.
void launchForkAndAddPrefetch(hipStream_t stream, const uint32_t* in, uint32_t* out,
                              size_t regionBytes) {
  hipStream_t side = nullptr;
  hipEvent_t fork = nullptr;
  hipEvent_t join = nullptr;
  HIP_CHECK(hipStreamCreate(&side));
  HIP_CHECK(hipEventCreateWithFlags(&fork, hipEventDisableTiming));
  HIP_CHECK(hipEventCreateWithFlags(&join, hipEventDisableTiming));

  // A completed producer lets the classic executor omit the GPU wait. Keep it pending
  // until the consumer has been submitted, both before and after the update.
  LinearAllocGuard<int> release(LinearAllocs::hipHostMalloc, sizeof(int), hipHostMallocCoherent);
  const long long timeoutTicks = 10'000'000LL * SpinTicksPerUs();
  auto launchFork = [&](hipGraphExec_t exec) {
    *release.ptr() = 0;
    const hipError_t status = hipGraphLaunch(exec, stream);
    *release.ptr() = 1;
    HIP_CHECK(status);
    HIP_CHECK(hipStreamSynchronize(stream));
  };

  hipGraph_t graph = captureFork(stream, side, fork, join, in, out, regionBytes, release.ptr(),
                                 timeoutTicks, false);
  hipGraphExec_t graphExec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  launchFork(graphExec);

  hipGraph_t updated = captureFork(stream, side, fork, join, in, out, regionBytes, release.ptr(),
                                   timeoutTicks, true);
  hipGraphNode_t errorNode = nullptr;
  hipGraphExecUpdateResult result = hipGraphExecUpdateError;
  HIP_CHECK(hipGraphExecUpdate(graphExec, updated, &errorNode, &result));
  REQUIRE(result == hipGraphExecUpdateSuccess);
  launchFork(graphExec);

  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipGraphDestroy(updated));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipEventDestroy(join));
  HIP_CHECK(hipEventDestroy(fork));
  HIP_CHECK(hipStreamDestroy(side));
}

// The text of a trace line after its "[pid:... tid: ...] " prefix.
std::string LineBody(const std::string& line) {
  const size_t tid = line.find("tid:");
  const size_t end = tid == std::string::npos ? std::string::npos : line.find("] ", tid);
  return end == std::string::npos ? line : line.substr(end + 2);
}

// The thread token ("tid: 0x...") of a trace line.
std::string LineThread(const std::string& line) {
  const size_t tid = line.find("tid:");
  const size_t end = tid == std::string::npos ? std::string::npos : line.find(']', tid);
  return end == std::string::npos ? std::string() : line.substr(tid, end - tid);
}

// The launch descriptor contents logged after |dispatch| on its thread: its "launch_desc"
// and "prefetch[N]" lines, without the line prefixes.
std::vector<std::string> LaunchDescriptorDump(const std::string& log,
                                              const std::string& dispatch) {
  std::vector<std::string> dump;
  const size_t pos = log.find(dispatch);
  if (pos == std::string::npos) {
    return dump;
  }
  const std::string thread = LineThread(dispatch);
  std::istringstream stream(log.substr(pos + dispatch.size()));
  std::string line;
  while (std::getline(stream, line)) {
    if (LineThread(line) != thread) {
      continue;
    }
    const std::string body = LineBody(line);
    if (body.rfind("launch_desc ", 0) != 0 && body.rfind("prefetch[", 0) != 0) {
      break;
    }
    dump.push_back(body);
  }
  return dump;
}

// The HW queue token ("HWq=0x...") of a trace line.
std::string LineQueue(const std::string& line) {
  const size_t pos = line.find("HWq=");
  const size_t end = pos == std::string::npos ? std::string::npos : line.find(',', pos);
  return end == std::string::npos ? std::string() : line.substr(pos, end - pos);
}

// Signal handles in AQL packets may carry hints in their low bits (AMD_SIGNAL_HINT_MASK):
// completion signals do when the CP supports them, dependencies never do.
constexpr uint64_t kSignalHintMask = 0x3F;

// The hex value after |key| on a trace line, without signal hints, or nullopt.
std::optional<uint64_t> SignalAfter(const std::string& line, const std::string& key) {
  const size_t pos = line.find(key);
  if (pos == std::string::npos) {
    return std::nullopt;
  }
  return std::strtoull(line.c_str() + pos + key.size(), nullptr, 16) & ~kSignalHintMask;
}

// The signals a trace line waits on: an ext dispatch's dep_signal, a barrier-AND/OR's
// dep_signal list, or a barrier-value packet's signal.
std::vector<uint64_t> WaitedSignals(const std::string& line) {
  std::vector<uint64_t> signals;
  const size_t list = line.find("dep_signal=[");
  if (list != std::string::npos) {
    std::istringstream stream(line.substr(list + 12, line.find(']', list) - list - 12));
    std::string item;
    while (std::getline(stream, item, ',')) {
      signals.push_back(std::strtoull(item.c_str(), nullptr, 16) & ~kSignalHintMask);
    }
  } else if (std::optional<uint64_t> dep = SignalAfter(line, "dep_signal=")) {
    signals.push_back(*dep);
  } else if (std::optional<uint64_t> value = SignalAfter(line, "), signal=")) {
    signals.push_back(*value);
  }
  return signals;
}

// Whether |consumer| waits on |producer|'s completion signal: in its own dep_signal, or in a
// barrier on its queue logged between |producer| and |consumer|.
bool WaitsOn(const std::string& log, const std::string& producer, const std::string& consumer) {
  const uint64_t signal = SignalAfter(producer, "completion_signal=").value_or(0);
  if (signal == 0) {
    return false;
  }
  auto waitsOnSignal = [signal](const std::string& line) {
    const std::vector<uint64_t> waits = WaitedSignals(line);
    return std::find(waits.begin(), waits.end(), signal) != waits.end();
  };
  if (waitsOnSignal(consumer)) {
    return true;
  }
  const size_t begin = log.find(producer);
  const size_t end = log.find(consumer);
  if (begin == std::string::npos || end == std::string::npos || end < begin) {
    return false;
  }
  const std::string queue = LineQueue(consumer);
  std::istringstream stream(log.substr(begin, end - begin));
  std::string line;
  while (std::getline(stream, line)) {
    const bool barrier = line.find("Barrier-AND Header") != std::string::npos ||
                         line.find("Barrier-OR Header") != std::string::npos ||
                         line.find("BarrierValue Header") != std::string::npos;
    if (barrier && LineQueue(line) == queue && waitsOnSignal(line)) {
      return true;
    }
  }
  return false;
}

// All dispatch lines of the trace for a 1D kernel of |workgroup| threads.
std::vector<std::string> DispatchLines(const std::string& log, uint32_t workgroup) {
  std::vector<std::string> lines;
  std::istringstream stream(log);
  std::string line;
  const std::string token = aqllog::WorkgroupToken(workgroup);
  while (std::getline(stream, line)) {
    if (aqllog::IsDispatchLine(line) && line.find(token) != std::string::npos) {
      lines.push_back(line);
    }
  }
  return lines;
}

}  // namespace

/**
 * Test Description
 * ------------------------
 *  - Internal child workload (only runs when driven by a parent case). On one stream,
 *    launches a kernel with a prefetch region, then captures two such launches, with
 *    different regions, into a graph and launches the graph several times, so the AQL
 *    trace holds both paths. Then updates two launched graphs with hipGraphExecUpdate, one
 *    dropping and one adding the prefetch, and launches each again. Last, adds the prefetch
 *    by update to the second branch of a fork.
 * Test source
 * ------------------------
 *  - catch/unit/kernel/hipExtDynDataPrefetch.cc
 */
HIP_TEST_CASE(Unit_hipExtDynDataPrefetch_AqlLog_ChildWorkload) {
  if (!aqllog::RunningAsChild()) {
    SUCCEED("Skipping child workload outside of parent-driven run");
    return;
  }
  constexpr size_t kRegionBytes = 16384;
  uint32_t* in = nullptr;
  uint32_t* out = nullptr;
  HIP_CHECK(hipMalloc(&in, kRegionBytes));
  HIP_CHECK(hipMalloc(&out, kRegionBytes));
  HIP_CHECK(hipMemset(in, 0, kRegionBytes));

  // The baseline and the graph run on the same stream, so on the same queue.
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));
  launchWithPrefetch(stream, kStreamWorkgroup, in, out, kRegionBytes);
  launchWithPrefetch(stream, kStreamHalfRegionWorkgroup, in, out, kRegionBytes / 2);
  HIP_CHECK(hipStreamSynchronize(stream));

  hipGraph_t graph = nullptr;
  hipGraphExec_t graphExec = nullptr;
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
  for (const uint32_t workgroup : kGraphWorkgroups) {
    launchWithPrefetch(stream, workgroup, in, out,
                       workgroup == kGraphHalfRegionWorkgroup ? kRegionBytes / 2 : kRegionBytes);
  }
  HIP_CHECK(hipStreamEndCapture(stream, &graph));
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  // Several launches put the replayed packets in different ring slots.
  for (int i = 0; i < kGraphLaunches; ++i) {
    HIP_CHECK(hipGraphLaunch(graphExec, stream));
  }
  HIP_CHECK(hipStreamSynchronize(stream));

  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipGraphDestroy(graph));

  launchAndUpdatePrefetch(stream, kUpdateRemovesWorkgroup, in, out, kRegionBytes, true);
  launchAndUpdatePrefetch(stream, kUpdateAddsWorkgroup, in, out, kRegionBytes, false);
  launchForkAndAddPrefetch(stream, in, out, kRegionBytes);
  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipFree(out));
  HIP_CHECK(hipFree(in));
}

/**
 * Test Description
 * ------------------------
 *  - A stream-captured launch keeps its prefetch regions: every graph replay of it is
 *    dispatched as format 4 with a launch descriptor, each pointing into its own ring
 *    slot, like the same launch on a plain stream.
 *  - The plain stream launch is the baseline. If it has a launch descriptor, so must every
 *    replay. If it does not while the queue has a metadata ring, prefetch was dropped and
 *    the test fails. Only a queue without a metadata ring, where launch descriptors cannot
 *    be used, skips.
 *  - Every launch descriptor holds the regions of its own launch, as logged for the same
 *    launch on a plain stream.
 *  - hipGraphExecUpdate to a launch without prefetch drops the launch descriptor, and to a
 *    launch with prefetch adds one. Adding it to a kernel that waits for another stream
 *    keeps the wait.
 *  - Runs with the default graph executor and with DEBUG_HIP_GRAPH_CLASSIC_PATH=1.
 * Test source
 * ------------------------
 *  - catch/unit/kernel/hipExtDynDataPrefetch.cc
 * Test requirements
 * ------------------------
 *  - Device supports dynamic data prefetch, ROCr backend
 */
HIP_TEST_CASE(Unit_hipExtDynDataPrefetch_GraphCaptureKeepsLaunchDescriptor) {
  if (aqllog::RunningAsChild()) {
    SUCCEED("Skipping parent driver inside child invocation");
    return;
  }
  int maxRegions = 0;
  HIP_CHECK(hipDeviceGetAttribute(&maxRegions, hipDeviceAttributeMaxDynDataPrefetchRegions, 0));
  if (maxRegions < 1) {
    HIP_SKIP_TEST("Device does not support prefetch regions");
    return;
  }
  // The test reads AQL packets from the runtime trace; only the ROCr backend dispatches AQL.
  if (HipTest::ActiveBackend() != HipTest::Backend::kRocr) {
    HIP_SKIP_TEST("Needs the ROCr backend for AQL packet tracing");
    return;
  }

  const char* classicPath = GENERATE("0", "1");
  INFO("DEBUG_HIP_GRAPH_CLASSIC_PATH=" << classicPath);
  // Level 6 adds the metadata packet lines, which show whether the queue has a metadata ring.
  const std::string log = aqllog::RunChildTest(
      kAqlChildTest, {{"AMD_LOG_LEVEL", "6"}, {"DEBUG_HIP_GRAPH_CLASSIC_PATH", classicPath}});

  const std::vector<std::string> baseline = DispatchLines(log, kStreamWorkgroup);
  // No dispatch line means the trace format changed or tracing is off: a harness failure.
  REQUIRE(baseline.size() == 1);
  INFO("stream dispatch: " << baseline[0]);
  const bool hasMetadataRing = log.find("Metadata Packet [wptr=") != std::string::npos;
  const int baselineFormat = aqllog::FieldValue(baseline[0], "amd_format=").value_or(-1);
  if (baselineFormat != kDispatchWithLaunchDescriptor) {
    if (hasMetadataRing) {
      FAIL("A prefetch launch on a queue with a metadata ring went out without a launch "
           "descriptor");
    }
    HIP_SKIP_TEST("No metadata ring on this queue, so launch descriptors are not in use");
    return;
  }
  // Format 4 with a NULL descriptor is never valid: the CP would not prefetch.
  REQUIRE(LaunchDescriptorPointer(baseline[0]).value_or(0) != 0);
  // The stream launch's descriptor is the reference for every graph dispatch: same kernel
  // arguments, region and hint.
  const std::vector<std::string> baselineDump = LaunchDescriptorDump(log, baseline[0]);
  INFO("stream launch descriptor: " << (baselineDump.size() > 1 ? baselineDump[1] : ""));
  REQUIRE(baselineDump.size() > 1);
  REQUIRE(baselineDump[1].rfind("prefetch[0]: ", 0) == 0);
  REQUIRE(aqllog::FieldValue(baselineDump[1], "mode=").value_or(0) != 0);
  // The half-region stream launch's descriptor, which must differ from the full one.
  const std::vector<std::string> halfBaseline = DispatchLines(log, kStreamHalfRegionWorkgroup);
  REQUIRE(halfBaseline.size() == 1);
  const std::vector<std::string> halfBaselineDump = LaunchDescriptorDump(log, halfBaseline[0]);
  REQUIRE(halfBaselineDump.size() == baselineDump.size());
  REQUIRE(halfBaselineDump != baselineDump);

  std::set<uint64_t> pointers;
  size_t replays = 0;
  for (const uint32_t workgroup : kGraphWorkgroups) {
    for (const std::string& line : DispatchLines(log, workgroup)) {
      INFO("graph dispatch: " << line);
      ++replays;
      REQUIRE(aqllog::FieldValue(line, "amd_format=").value_or(-1) ==
              kDispatchWithLaunchDescriptor);
      const uint64_t pointer = LaunchDescriptorPointer(line).value_or(0);
      REQUIRE(pointer != 0);
      REQUIRE(LaunchDescriptorDump(log, line) ==
              (workgroup == kGraphHalfRegionWorkgroup ? halfBaselineDump : baselineDump));
      pointers.insert(pointer);
    }
  }
  REQUIRE(replays == std::size(kGraphWorkgroups) * kGraphLaunches);
  // Each replayed packet points at the descriptor of its own slot, not a captured one.
  REQUIRE(pointers.size() == replays);

  // Before and after hipGraphExecUpdate.
  const std::vector<std::string> removed = DispatchLines(log, kUpdateRemovesWorkgroup);
  REQUIRE(removed.size() == 2);
  INFO("update removing prefetch: " << removed[0] << " -> " << removed[1]);
  REQUIRE(aqllog::FieldValue(removed[0], "amd_format=").value_or(-1) ==
          kDispatchWithLaunchDescriptor);
  REQUIRE(LaunchDescriptorPointer(removed[0]).value_or(0) != 0);
  REQUIRE(aqllog::FieldValue(removed[1], "amd_format=").value_or(-1) !=
          kDispatchWithLaunchDescriptor);

  const std::vector<std::string> added = DispatchLines(log, kUpdateAddsWorkgroup);
  REQUIRE(added.size() == 2);
  INFO("update adding prefetch: " << added[0] << " -> " << added[1]);
  REQUIRE(aqllog::FieldValue(added[0], "amd_format=").value_or(-1) !=
          kDispatchWithLaunchDescriptor);
  REQUIRE(aqllog::FieldValue(added[1], "amd_format=").value_or(-1) ==
          kDispatchWithLaunchDescriptor);
  REQUIRE(LaunchDescriptorPointer(added[1]).value_or(0) != 0);
  REQUIRE(LaunchDescriptorDump(log, added[1]) == baselineDump);

  // The consumer of the fork waits on its producer's completion signal before and after the
  // update.
  const std::vector<std::string> producer = DispatchLines(log, kForkProducerWorkgroup);
  const std::vector<std::string> consumer = DispatchLines(log, kForkConsumerWorkgroup);
  REQUIRE(producer.size() == 2);
  REQUIRE(consumer.size() == 2);
  INFO("fork consumer: " << consumer[0] << " -> " << consumer[1]);
  REQUIRE(WaitsOn(log, producer[0], consumer[0]));
  REQUIRE(aqllog::FieldValue(consumer[1], "amd_format=").value_or(-1) ==
          kDispatchWithLaunchDescriptor);
  REQUIRE(LaunchDescriptorDump(log, consumer[1]) == baselineDump);
  REQUIRE(WaitsOn(log, producer[1], consumer[1]));
}


/**
 * Test Description
 * ------------------------
 * Functional test: launch a DAXPY kernel cooperatively with L2 prefetch of
 * both input buffers through hipLaunchKernelExC, hipDrvLaunchKernelEx and a
 * stream-captured hipLaunchKernelExC and verify correctness. A plain cooperative
 * launch afterwards must also produce correct results.
 * Devices without cooperative launch or dynamic data prefetch support skip this test.
 *
 * Test source
 * ------------------------
 *    - catch/unit/kernel/hipExtDynDataPrefetch.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.5
 */
HIP_TEST_CASE(Unit_hipExtDynDataPrefetch_Cooperative) {
  int maxRegions = 0;
  HIP_CHECK(hipDeviceGetAttribute(&maxRegions, hipDeviceAttributeMaxDynDataPrefetchRegions, 0));
  if (maxRegions < 2) {
    HIP_SKIP_TEST("Device does not support >= 2 prefetch regions");
    return;
  }
  int cooperativeLaunch = 0;
  HIP_CHECK(hipDeviceGetAttribute(&cooperativeLaunch, hipDeviceAttributeCooperativeLaunch, 0));
  if (!cooperativeLaunch) {
    HIP_SKIP_TEST("Device does not support cooperative launch");
    return;
  }

  constexpr int N = 1024;
  constexpr int blockSize = 256;
  constexpr float alpha = 2.0f;
  size_t bytes = N * sizeof(float);

  float* d_A = nullptr;
  float* d_B = nullptr;
  float* d_C = nullptr;
  HIP_CHECK(hipMalloc(&d_A, bytes));
  HIP_CHECK(hipMalloc(&d_B, bytes));
  HIP_CHECK(hipMalloc(&d_C, bytes));

  std::vector<float> h_A(N, 1.0f), h_B(N, 2.0f), h_C(N);
  HIP_CHECK(hipMemcpy(d_A, h_A.data(), bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_B, h_B.data(), bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(d_C, 0, bytes));

  hipExtDynDataPrefetchConfig prefetchConfig = {};
  prefetchConfig.numRegions = 2;
  prefetchConfig.temporal = hipExtDynDataPrefetchTemporalRegular;
  float* inputs[] = {d_A, d_B};
  for (int i = 0; i < 2; ++i) {
    prefetchConfig.regions[i].address = inputs[i];
    prefetchConfig.regions[i].width = bytes;
    prefetchConfig.regions[i].height = 1;
    prefetchConfig.regions[i].stride = bytes;
  }

  hipLaunchAttribute attrs[2] = {};
  attrs[0].id = hipLaunchAttributeCooperative;
  attrs[0].val.cooperative = 1;
  attrs[1] = makeDynDataPrefetchAttr(&prefetchConfig);

  int n = N;
  void* args[] = {&d_A, &d_B, &d_C, const_cast<float*>(&alpha), &n};

  SECTION("hipLaunchKernelExC") {
    hipLaunchConfig_t config = {};
    config.gridDim = dim3{N / blockSize, 1, 1};
    config.blockDim = dim3{blockSize, 1, 1};
    config.attrs = attrs;
    config.numAttrs = 2;
    HIP_CHECK(hipLaunchKernelExC(&config, reinterpret_cast<void*>(daxpyKernel), args));
  }

  SECTION("hipDrvLaunchKernelEx") {
    hipFunction_t function = nullptr;
    HIP_CHECK(hipGetFuncBySymbol(&function, reinterpret_cast<void*>(daxpyKernel)));
    HIP_LAUNCH_CONFIG config = {};
    config.gridDimX = N / blockSize;
    config.gridDimY = 1;
    config.gridDimZ = 1;
    config.blockDimX = blockSize;
    config.blockDimY = 1;
    config.blockDimZ = 1;
    config.attrs = attrs;
    config.numAttrs = 2;
    HIP_CHECK(hipDrvLaunchKernelEx(&config, function, args, nullptr));
  }

  SECTION("hipLaunchKernelExC stream capture") {
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));
    hipLaunchConfig_t config = {};
    config.gridDim = dim3{N / blockSize, 1, 1};
    config.blockDim = dim3{blockSize, 1, 1};
    config.stream = stream;
    config.attrs = attrs;
    config.numAttrs = 2;
    hipGraph_t graph = nullptr;
    hipGraphExec_t graphExec = nullptr;
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    HIP_CHECK(hipLaunchKernelExC(&config, reinterpret_cast<void*>(daxpyKernel), args));
    HIP_CHECK(hipStreamEndCapture(stream, &graph));
    HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
    HIP_CHECK(hipGraphLaunch(graphExec, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipGraphExecDestroy(graphExec));
    HIP_CHECK(hipGraphDestroy(graph));
    HIP_CHECK(hipStreamDestroy(stream));
  }
  HIP_CHECK(hipDeviceSynchronize());

  HIP_CHECK(hipMemcpy(h_C.data(), d_C, bytes, hipMemcpyDeviceToHost));
  for (int i = 0; i < N; ++i) {
    REQUIRE(h_C[i] == Catch::Approx(1.0f + alpha * 2.0f).epsilon(1e-5f));
  }

  HIP_CHECK(hipMemset(d_C, 0, bytes));
  HIP_CHECK(hipLaunchCooperativeKernel(reinterpret_cast<void*>(daxpyKernel), dim3(N / blockSize),
                                       dim3(blockSize), args, 0, nullptr));
  HIP_CHECK(hipDeviceSynchronize());

  HIP_CHECK(hipMemcpy(h_C.data(), d_C, bytes, hipMemcpyDeviceToHost));
  for (int i = 0; i < N; ++i) {
    REQUIRE(h_C[i] == Catch::Approx(1.0f + alpha * 2.0f).epsilon(1e-5f));
  }

  HIP_CHECK(hipFree(d_A));
  HIP_CHECK(hipFree(d_B));
  HIP_CHECK(hipFree(d_C));
}

/**
 * End doxygen group KernelTest.
 * @}
 */
