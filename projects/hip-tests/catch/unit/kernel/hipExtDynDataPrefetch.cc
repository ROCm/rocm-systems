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

#if HT_AMD && HT_LINUX

#include <hip_test_aqllog.hh>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iterator>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <thread>

namespace {

namespace aqllog = hip::aqllog;

constexpr char kAqlChildTest[] = "Unit_hipExtDynDataPrefetch_AqlLog_ChildWorkload";
// Workgroup sizes that identify this test's dispatches in the AQL trace.
constexpr uint32_t kStreamWorkgroup = 96;
constexpr uint32_t kGraphWorkgroups[] = {97, 98};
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
// A graph forked at its start, launched behind a busy kernel, so its side branch starts with
// a fork wait. The side kernel is format 3 (no prefetch) in one launch and format 4 in the
// other.
struct ForkWaitWorkgroups {
  uint32_t busy;
  uint32_t main;
  uint32_t side;
};
constexpr ForkWaitWorkgroups kForkWaitFormat3 = {104, 105, 106};
constexpr ForkWaitWorkgroups kForkWaitFormat4 = {107, 108, 109};
// amd_format of an ext kernel dispatch that carries a launch descriptor
// (HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH_LD).
constexpr int kDispatchWithLaunchDescriptor = 4;
// amd_format of an ext kernel dispatch without one, which has a dep_signal instead
// (HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH).
constexpr int kExtDispatch = 3;

__global__ void prefetchedReadKernel(const uint32_t* in, uint32_t* out) {
  out[threadIdx.x] = in[threadIdx.x] + 1;
}

// Keeps its stream busy until the host sets |*flag|.
__global__ void waitForHostFlag(const uint32_t* flag) {
  while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == 0) {
    __builtin_amdgcn_s_sleep(1);
  }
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
                       bool consumerPrefetch) {
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
  launchWithPrefetch(stream, kForkProducerWorkgroup, in, out, regionBytes, false);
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

  hipGraph_t graph = captureFork(stream, side, fork, join, in, out, regionBytes, false);
  hipGraphExec_t graphExec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(graphExec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));

  hipGraph_t updated = captureFork(stream, side, fork, join, in, out, regionBytes, true);
  hipGraphNode_t errorNode = nullptr;
  hipGraphExecUpdateResult result = hipGraphExecUpdateError;
  HIP_CHECK(hipGraphExecUpdate(graphExec, updated, &errorNode, &result));
  REQUIRE(result == hipGraphExecUpdateSuccess);
  HIP_CHECK(hipGraphLaunch(graphExec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));

  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipGraphDestroy(updated));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipEventDestroy(join));
  HIP_CHECK(hipEventDestroy(fork));
  HIP_CHECK(hipStreamDestroy(side));
}

// Launches a graph forked at its start (main kernel on |stream|, side kernel on another
// stream) while |stream| is still busy, so the side branch must wait for |stream|'s prior work.
void launchForkBehindBusyStream(hipStream_t stream, const uint32_t* in, uint32_t* out,
                                size_t regionBytes, bool prefetch,
                                const ForkWaitWorkgroups& workgroups) {
  hipStream_t side = nullptr;
  hipEvent_t fork = nullptr;
  hipEvent_t join = nullptr;
  HIP_CHECK(hipStreamCreate(&side));
  HIP_CHECK(hipEventCreateWithFlags(&fork, hipEventDisableTiming));
  HIP_CHECK(hipEventCreateWithFlags(&join, hipEventDisableTiming));

  hipGraph_t graph = nullptr;
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
  HIP_CHECK(hipEventRecord(fork, stream));
  HIP_CHECK(hipStreamWaitEvent(side, fork, 0));
  launchWithPrefetch(stream, workgroups.main, in, out, regionBytes, prefetch);
  launchWithPrefetch(side, workgroups.side, in, out + kForkPeerOutOffset, regionBytes, prefetch);
  HIP_CHECK(hipEventRecord(join, side));
  HIP_CHECK(hipStreamWaitEvent(stream, join, 0));
  HIP_CHECK(hipStreamEndCapture(stream, &graph));
  hipGraphExec_t graphExec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));

  uint32_t* flag = nullptr;
  HIP_CHECK(hipHostMalloc(&flag, sizeof(*flag), hipHostMallocCoherent));
  *flag = 0;
  hipLaunchKernelGGL(waitForHostFlag, dim3(1), dim3(workgroups.busy), 0, stream, flag);
  HIP_CHECK(hipGetLastError());
  // Released only after the graph launch, so the side branch is queued behind the busy kernel.
  std::thread release([flag] {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    __atomic_store_n(flag, 1u, __ATOMIC_RELEASE);
  });
  HIP_CHECK(hipGraphLaunch(graphExec, stream));
  release.join();
  HIP_CHECK(hipStreamSynchronize(stream));

  HIP_CHECK(hipHostFree(flag));
  HIP_CHECK(hipGraphExecDestroy(graphExec));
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

// The completion signal handle on a trace line ("0x..."), or an empty string when it is 0.
std::string CompletionSignal(const std::string& line) {
  constexpr char kKey[] = "completion_signal=";
  const size_t pos = line.find(kKey);
  if (pos == std::string::npos) {
    return std::string();
  }
  const size_t begin = pos + sizeof(kKey) - 1;
  const std::string signal = line.substr(begin, line.find(',', begin) - begin);
  return signal == "0x0" ? std::string() : signal;
}

// Whether |consumer| waits on |producer|'s completion signal: in its own dep_signal, or in a
// barrier on its queue logged between |producer| and |consumer|.
bool WaitsOn(const std::string& log, const std::string& producer, const std::string& consumer) {
  const std::string signal = CompletionSignal(producer);
  if (signal.empty()) {
    return false;
  }
  if (consumer.find("dep_signal=" + signal + ",") != std::string::npos) {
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
    if (!barrier || LineQueue(line) != queue) {
      continue;
    }
    // The signals a barrier waits on are logged before its own completion signal.
    const std::string waits = line.substr(0, line.find("completion_signal="));
    if (waits.find(signal + ",") != std::string::npos ||
        waits.find(signal + "]") != std::string::npos) {
      return true;
    }
  }
  return false;
}

// How |consumer| waits for the work queued on |anchor|'s queue up to |anchor|.
enum class ForkWait { kNone, kEmbedded, kBarrier };

// Whether |consumer| waits on a signal that a packet on |anchor|'s queue completes at or after
// |anchor|: in its own dep_signal (kEmbedded), or in a barrier on its queue logged between the
// two (kBarrier).
ForkWait WaitOnQueueAfter(const std::string& log, const std::string& anchor,
                          const std::string& consumer) {
  const size_t begin = log.find(anchor);
  const size_t end = log.find(consumer);
  if (begin == std::string::npos || end == std::string::npos || end < begin) {
    return ForkWait::kNone;
  }
  const std::string window = log.substr(begin, end - begin);
  const std::string anchorQueue = LineQueue(anchor);
  std::set<std::string> signals;
  {
    std::istringstream stream(window);
    std::string line;
    while (std::getline(stream, line)) {
      if (LineQueue(line) == anchorQueue && !CompletionSignal(line).empty()) {
        signals.insert(CompletionSignal(line));
      }
    }
  }
  for (const std::string& signal : signals) {
    if (consumer.find("dep_signal=" + signal + ",") != std::string::npos) {
      return ForkWait::kEmbedded;
    }
  }
  const std::string consumerQueue = LineQueue(consumer);
  std::istringstream stream(window);
  std::string line;
  while (std::getline(stream, line)) {
    const bool barrier = line.find("Barrier-AND Header") != std::string::npos ||
                         line.find("Barrier-OR Header") != std::string::npos ||
                         line.find("BarrierValue Header") != std::string::npos;
    if (!barrier || LineQueue(line) != consumerQueue) {
      continue;
    }
    const std::string waits = line.substr(0, line.find("completion_signal="));
    for (const std::string& signal : signals) {
      if (waits.find(signal + ",") != std::string::npos ||
          waits.find(signal + "]") != std::string::npos) {
        return ForkWait::kBarrier;
      }
    }
  }
  return ForkWait::kNone;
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
 *    launches a kernel with a prefetch region, then captures two such launches into a
 *    graph and launches the graph several times, so the AQL trace holds both paths. Then
 *    updates two launched graphs with hipGraphExecUpdate, one dropping and one adding the
 *    prefetch, and launches each again. Then adds the prefetch by update to the second
 *    branch of a fork. Last, launches a graph forked at its start behind a busy kernel,
 *    without and with prefetch.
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
  HIP_CHECK(hipStreamSynchronize(stream));

  hipGraph_t graph = nullptr;
  hipGraphExec_t graphExec = nullptr;
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
  for (const uint32_t workgroup : kGraphWorkgroups) {
    launchWithPrefetch(stream, workgroup, in, out, kRegionBytes);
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
  launchForkBehindBusyStream(stream, in, out, kRegionBytes, false, kForkWaitFormat3);
  launchForkBehindBusyStream(stream, in, out, kRegionBytes, true, kForkWaitFormat4);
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
 *  - Every launch descriptor holds the same regions as the plain stream launch's.
 *  - hipGraphExecUpdate to a launch without prefetch drops the launch descriptor, and to a
 *    launch with prefetch adds one. Adding it to a kernel that waits for another stream
 *    keeps the wait.
 *  - A graph branch on another stream waits for the launch stream's earlier work: with the
 *    default executor in its first kernel's dep_signal when that kernel is format 3, and in
 *    a barrier ahead of it when it is format 4, whose launch descriptor stays intact.
 *  - Runs with the default graph executor and with DEBUG_HIP_GRAPH_CLASSIC_PATH=1.
 * Test source
 * ------------------------
 *  - catch/unit/kernel/hipExtDynDataPrefetch.cc
 * Test requirements
 * ------------------------
 *  - Device supports dynamic data prefetch, Linux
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
      REQUIRE(LaunchDescriptorDump(log, line) == baselineDump);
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

  // A graph launched behind busy work: the side branch's first kernel waits for it.
  for (const ForkWaitWorkgroups& workgroups : {kForkWaitFormat3, kForkWaitFormat4}) {
    const std::vector<std::string> busy = DispatchLines(log, workgroups.busy);
    const std::vector<std::string> side = DispatchLines(log, workgroups.side);
    REQUIRE(busy.size() == 1);
    REQUIRE(side.size() == 1);
    INFO("busy kernel: " << busy[0] << "\nside kernel: " << side[0]);
    const ForkWait wait = WaitOnQueueAfter(log, busy[0], side[0]);
    const int format = aqllog::FieldValue(side[0], "amd_format=").value_or(-1);
    if (workgroups.side == kForkWaitFormat3.side) {
      // Format 3 carries the wait in its own dep_signal; the classic executor uses a barrier.
      REQUIRE(format == kExtDispatch);
      REQUIRE(wait == (std::string(classicPath) == "1" ? ForkWait::kBarrier
                                                         : ForkWait::kEmbedded));
    } else {
      // Format 4 holds the launch descriptor there, so the wait is a barrier ahead of it.
      REQUIRE(format == kDispatchWithLaunchDescriptor);
      REQUIRE(wait == ForkWait::kBarrier);
      REQUIRE(LaunchDescriptorPointer(side[0]).value_or(0) != 0);
      REQUIRE(LaunchDescriptorDump(log, side[0]) == baselineDump);
    }
  }
}

#endif  // HT_AMD && HT_LINUX

/**
 * End doxygen group KernelTest.
 * @}
 */
