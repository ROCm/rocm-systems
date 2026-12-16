/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <algorithm>
#include <atomic>

#include <hip_test_common.hh>
#include <hip_test_kernels.hh>

#include "stream_capture_common.hh"

/**
 * @addtogroup hipLaunchHostFunc hipLaunchHostFunc
 * @{
 * @ingroup GraphTest
 * `hipLaunchHostFunc(hipStream_t stream, hipHostFn_t fn, void *userData)` -
 * enqueues a host function call in a stream
 */

#if HT_NVIDIA
static void hostNodeCallbackDummy(void* data) { REQUIRE(data == nullptr); }
#endif

static void hostNodeCallback(void* data) {
  float** userData = static_cast<float**>(data);

  float input_data = *(userData[0]);
  float output_data = *(userData[1]);
  REQUIRE(input_data == output_data);
}

/**
 * Test Description
 * ------------------------
 *    - Test to verify API behavior with invalid arguments:
 *        -# Stream is legacy/nullptr stream
 *        -# Function is nullptr
 *        -# Stream is uninitialized
 * Test source
 * ------------------------
 *    - catch\unit\graph\hipLaunchHostFunc.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.3
 */
HIP_TEST_CASE(Unit_hipLaunchHostFunc_Negative_Parameters) {
  StreamGuard stream_guard(Streams::created);
  hipStream_t stream = stream_guard.stream();
  hipGraph_t graph{nullptr};
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
#if HT_NVIDIA  // EXSWHTEC-228
  SECTION("Pass stream as nullptr") {
    hipHostFn_t fn = hostNodeCallbackDummy;
    HIP_CHECK_ERROR(hipLaunchHostFunc(nullptr, fn, nullptr), hipErrorStreamCaptureImplicit);
  }
#endif
  SECTION("Pass functions as nullptr") {
    HIP_CHECK_ERROR(hipLaunchHostFunc(stream, nullptr, nullptr), hipErrorInvalidValue);
  }
  HIP_CHECK(hipStreamEndCapture(stream, &graph));
  HIP_CHECK(hipGraphDestroy(graph));
}

/**
 * Test Description
 * ------------------------
 *    - Test to verify enquing a host function into a stream, which checks if
 * the captured computation result is correct
 * Test source
 * ------------------------
 *    - catch\unit\graph\hipLaunchHostFunc.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.3
 */
HIP_TEST_CASE(Unit_hipLaunchHostFunc_Positive_Functional) {
  LinearAllocGuard<float> A_h(LinearAllocs::malloc, sizeof(float));
  LinearAllocGuard<float> B_h(LinearAllocs::malloc, sizeof(float));
  LinearAllocGuard<float> A_d(LinearAllocs::hipMalloc, sizeof(float));

  hipGraph_t graph{nullptr};
  hipGraphExec_t graphExec{nullptr};
  StreamGuard stream_guard(Streams::created);
  hipStream_t stream = stream_guard.stream();

  const hipStreamCaptureMode captureMode = hipStreamCaptureModeGlobal;

  HIP_CHECK(hipStreamBeginCapture(stream, captureMode));
  captureSequenceSimple(A_h.host_ptr(), A_d.ptr(), B_h.host_ptr(), 1, stream);

  hipHostFn_t fn = hostNodeCallback;
  float* data[2] = {A_h.host_ptr(), B_h.host_ptr()};
  HIP_CHECK(hipLaunchHostFunc(stream, fn, static_cast<void*>(data)));

  HIP_CHECK(hipStreamEndCapture(stream, &graph));
  // Validate end capture is successful
  REQUIRE(graph != nullptr);

  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));

  // Replay the recorded sequence multiple times
  for (size_t i = 0; i < kLaunchIters; i++) {
    std::fill_n(A_h.host_ptr(), 1, static_cast<float>(i));
    HIP_CHECK(hipGraphLaunch(graphExec, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    ArrayFindIfNot(B_h.host_ptr(), static_cast<float>(i), 1);
  }

  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipGraphDestroy(graph));
}

static void thread_func_pos(hipStream_t* stream, hipHostFn_t fn, float** data) {
  HIP_CHECK_THREAD(hipLaunchHostFunc(*stream, fn, static_cast<void*>(data)));
}

/**
 * Test Description
 * ------------------------
 *    - Test to verify enquing a host function into a stream on a different
 * thread, which checks if the captured computation result is correct
 * Test source
 * ------------------------
 *    - catch\unit\graph\hipLaunchHostFunc.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.3
 */
HIP_TEST_CASE(Unit_hipLaunchHostFunc_Positive_Thread) {
  LinearAllocGuard<float> A_h(LinearAllocs::malloc, sizeof(float));
  LinearAllocGuard<float> B_h(LinearAllocs::malloc, sizeof(float));
  LinearAllocGuard<float> A_d(LinearAllocs::hipMalloc, sizeof(float));

  hipGraph_t graph{nullptr};
  hipGraphExec_t graphExec{nullptr};
  StreamGuard stream_guard(Streams::created);
  hipStream_t stream = stream_guard.stream();

  const hipStreamCaptureMode captureMode = hipStreamCaptureModeGlobal;

  HIP_CHECK(hipStreamBeginCapture(stream, captureMode));
  captureSequenceSimple(A_h.host_ptr(), A_d.ptr(), B_h.host_ptr(), 1, stream);

  hipHostFn_t fn = hostNodeCallback;
  float* data[2] = {A_h.host_ptr(), B_h.host_ptr()};
  std::thread t(thread_func_pos, &stream, fn, data);
  t.join();
  HIP_CHECK_THREAD_FINALIZE();

  HIP_CHECK(hipStreamEndCapture(stream, &graph));
  // Validate end capture is successful
  REQUIRE(graph != nullptr);

  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));

  // Replay the recorded sequence multiple times
  for (size_t i = 0; i < kLaunchIters; i++) {
    std::fill_n(A_h.host_ptr(), 1, static_cast<float>(i));
    HIP_CHECK(hipGraphLaunch(graphExec, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    ArrayFindIfNot(B_h.host_ptr(), static_cast<float>(i), 1);
  }

  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipGraphDestroy(graph));
}
namespace {
__global__ void kernelA(double* arrayA, size_t size) {
  const size_t x = threadIdx.x + blockDim.x * blockIdx.x;
  if (x < size) {
    arrayA[x] *= 2.0;
  }
}

struct set_vector_args {
  double* h_array;
  size_t size;
  double value;
};

static void set_vector(void* args) {
  const auto* h_args = reinterpret_cast<set_vector_args*>(args);
  std::fill_n(h_args->h_array, h_args->size, h_args->value);
}
}  // namespace

/**
 * Test Description
 * ------------------------
 *    - Captures a host function that fills a host buffer, then H2D copy, kernel and D2H copy of
 *      that buffer, launches the graph once and checks the result: the H2D copy must see what the
 *      host function wrote, because it runs after it in stream order.
 *
 *      1. hipMallocAsync the device array.
 *      2. Host function: fill the host array with 2.0.
 *      3. H2D copy of the host array, kernelA doubles each element, D2H copy back.
 *      4. hipFreeAsync; end capture, instantiate, launch, synchronize.
 *      5. Every element must be 4.0.
 *
 *      The host array is pinned, allocated with hipHostMalloc or malloc + hipHostRegister (one run
 *      each), so the copy reads it when the copy runs on the stream, after the host function. A
 *      pageable source is not guaranteed to be read after earlier stream work: depending on size,
 *      device and settings, the runtime may copy it on the CPU when the copy is issued, before the
 *      host function has filled it. CUDA does not guarantee it either: with a pageable buffer this
 *      test fails on CUDA, with the first 2 MiB coming back as 0 (ROCM-35063).
 * Test source
 * ------------------------
 *    - unit/graph/hipLaunchHostFuncWithGraph.cc
 */
HIP_TEST_CASE(Unit_hipLaunchHostFunc_H2D_Kernel_D2H_Capture) {
  constexpr int numOfBlocks = 1024;
  constexpr int threadsPerBlock = 1024;
  constexpr size_t arraySize = 1U << 20;  // 1,048,576
  constexpr double initValue = 2.0;

  double* d_arrayA = nullptr;
  // Pinned, so the H2D copy reads it in stream order (see the test description)
  const LinearAllocs host_alloc =
      GENERATE(LinearAllocs::hipHostMalloc, LinearAllocs::mallocAndRegister);
  CAPTURE(to_string(host_alloc));
  LinearAllocGuard<double> h_alloc(host_alloc, arraySize * sizeof(double));
  double* const h_array = h_alloc.host_ptr();
  std::fill_n(h_array, arraySize, 0.0);

  // Guarded so the stream is destroyed during unwind if a check below throws.
  // Global-mode capture blocks allocation process-wide, so a leaked capture
  // fails every later test that allocates.
  StreamGuard stream_guard(Streams::created);
  hipStream_t captureStream = stream_guard.stream();

  // Begin stream capture
  HIP_CHECK(hipStreamBeginCapture(captureStream, hipStreamCaptureModeGlobal));

  // Device alloc (async so it belongs to the captured stream)
  HIP_CHECK(hipMallocAsync(reinterpret_cast<void**>(&d_arrayA), arraySize * sizeof(double),
                           captureStream));

  // Initialize host data via a host function in the stream
  set_vector_args args{h_array, arraySize, initValue};
  HIP_CHECK(hipLaunchHostFunc(captureStream, set_vector, &args));

  // HtoD copy
  HIP_CHECK(hipMemcpyAsync(d_arrayA, h_array, arraySize * sizeof(double),
                           hipMemcpyHostToDevice, captureStream));

  // KernelA only
  kernelA<<<numOfBlocks, threadsPerBlock, 0, captureStream>>>(d_arrayA, arraySize);
  HIP_CHECK(hipGetLastError());

  // DtoH copy
  HIP_CHECK(hipMemcpyAsync(h_array, d_arrayA, arraySize * sizeof(double),
                           hipMemcpyDeviceToHost, captureStream));

  // Free device memory inside the graph
  HIP_CHECK(hipFreeAsync(d_arrayA, captureStream));

  // End capture -> graph
  hipGraph_t graph{};
  HIP_CHECK(hipStreamEndCapture(captureStream, &graph));

  // Instantiate and launch
  hipGraphExec_t graphExec{};
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipGraphLaunch(graphExec, captureStream));
  HIP_CHECK(hipStreamSynchronize(captureStream));

  // Validate: each element should be initValue * 2.0
  const double expected = initValue * 2.0;
  for (size_t i = 0; i < arraySize; ++i) {
    REQUIRE(h_array[i] == expected);
  }

  // Cleanup
  HIP_CHECK(hipGraphExecDestroy(graphExec));
}


namespace {
__global__ void spin_then_set(int* flag, long long spin_ticks) {
#if HT_NVIDIA
  long long start = clock64();
  while ((clock64() - start) < spin_ticks) { /* spin */ }
#else
  unsigned long long start = wall_clock64();
  while ((wall_clock64() - start) < static_cast<unsigned long long>(spin_ticks)) {
    __builtin_amdgcn_s_sleep(10);
  }
#endif
  *flag = 1;
}
__global__ void noop() {}

constexpr int kSdmaCopyElements = 1 << 20;
constexpr size_t kSdmaCopyBytes = kSdmaCopyElements * sizeof(int);
}  // namespace

/**
 * Test Description
 * ------------------------
 *    - Regression test: leading-PacketBatch cross-dep barrier must be dispatched
 *      before an uncaptured first node in a consumer segment.
 *
 *      Graph (direct API):
 *
 *        K_dummy  [root, stream 0]  ─────────────────────────┐
 *        K_prod   [root, stream 1]  spin then set *d_flag=1  │
 *        DtoH     [captured, seg1]  d_flag→h_flag            │
 *                                        │ cross-stream dep  │ join
 *                                        ▼                   ▼
 *                         host_node  [UNCAPTURED, JOIN] reads h_flag → h_cb_saw
 *                         DtoH       [captured]         d_flag → h_out
 *
 *      K_dummy forces 2 level-0 segments → 2 HW queues.  K_prod runs on HW
 *      queue 1; the consumer segment on HW queue 0.  host_node is always
 *      non-capturable (hipGraphAddHostNode).  BuildSyncPlan parks the cross-dep
 *      BARRIER_AND in the leading empty batch[0] of the consumer segment.
 *
 *      With the fix:    batch[0] dispatched before host_node markers → callback
 *                       runs after K_prod's DtoH completes → h_cb_saw==1 ✓
 *      Without the fix: batch[0] skipped → callback fires while K_prod spins
 *                       → h_cb_saw==0  FAIL ✗
 *
 * Test source
 * ------------------------
 *    - catch/unit/graph/hipLaunchHostFuncWithGraph.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.3
 */
HIP_TEST_CASE(Unit_hipLaunchHostFunc_CrossStreamDep_UncapturedFirstNode) {
  // ~500ms spin ensures K_prod is still running when HW queue 0 hits the
  // host_node markers (microseconds) if the barrier is missing. The budget is
  // scaled by the device's wall-clock rate so the duration is identical across
  // architectures and clock states (see catch/include/utils.hh).
  int ticks_per_ms = 0;
#if HT_NVIDIA
  HIP_CHECK(hipDeviceGetAttribute(&ticks_per_ms, hipDeviceAttributeClockRate, 0));
#else
  HIP_CHECK(hipDeviceGetAttribute(&ticks_per_ms, hipDeviceAttributeWallClockRate, 0));
#endif
  if (ticks_per_ms == 0) {
    ticks_per_ms = 1000;  // 1000 kHz fallback when the attribute is unavailable
  }
  const long long kSpin = static_cast<long long>(ticks_per_ms) * 500;  // ~500 ms
  constexpr int kExpected = 1;

  int* h_flag{};   // written by K_prod's captured DtoH on HW queue 1
  int* h_cb_saw{}; // value h_flag had when the host callback fired
  int* h_out{};    // captured DtoH of d_flag after the barrier (sanity check)
  HIP_CHECK(hipHostMalloc(&h_flag,   sizeof(int), hipHostMallocDefault));
  HIP_CHECK(hipHostMalloc(&h_cb_saw, sizeof(int), hipHostMallocDefault));
  HIP_CHECK(hipHostMalloc(&h_out,    sizeof(int), hipHostMallocDefault));

  int *d_flag{};
  HIP_CHECK(hipMalloc(&d_flag, sizeof(int)));

  hipGraph_t graph{};
  HIP_CHECK(hipGraphCreate(&graph, 0));

  // K_dummy: forces a second level-0 segment so the scheduler allocates 2 HW queues.
  hipGraphNode_t dummy_node{};
  {
    hipKernelNodeParams p{};
    p.func = reinterpret_cast<void*>(noop);
    p.gridDim = dim3(1); p.blockDim = dim3(1);
    HIP_CHECK(hipGraphAddKernelNode(&dummy_node, graph, nullptr, 0, &p));
  }

  // K_prod: spins then writes *d_flag=1 — runs on stream_id=1 (HW queue 1).
  hipGraphNode_t prod_node{};
  {
    long long spin = kSpin;
    void* args[] = {&d_flag, &spin};
    hipKernelNodeParams p{};
    p.func = reinterpret_cast<void*>(spin_then_set);
    p.gridDim = dim3(1); p.blockDim = dim3(1); p.kernelParams = args;
    HIP_CHECK(hipGraphAddKernelNode(&prod_node, graph, nullptr, 0, &p));
  }

  // Captured DtoH: d_flag→h_flag on the same segment as K_prod (stream_id=1).
  // hipHostMalloc gives registered SVM → blit path → captured.
  hipGraphNode_t dtoh_flag_node{};
  HIP_CHECK(hipGraphAddMemcpyNode1D(&dtoh_flag_node, graph, &prod_node, 1,
                                    h_flag, d_flag, sizeof(int), hipMemcpyDeviceToHost));

  // host_node: JOIN on dummy_node and dtoh_flag_node → starts a new segment
  // with itself as first_node (first_node_is_uncaptured = true).
  // The cross-dep BARRIER_AND lives in batch[0]; the fix dispatches it before
  // this node's GPU markers so the callback cannot fire before K_prod finishes.
  struct CbArgs { int* h_flag; int* h_cb_saw; };
  CbArgs cb_args{h_flag, h_cb_saw};
  hipGraphNode_t host_node{};
  hipHostNodeParams host_params{};
  host_params.fn = [](void* ud) {
    auto* a = static_cast<CbArgs*>(ud);
    *a->h_cb_saw = *a->h_flag; // 1 with fix, 0 without
  };
  host_params.userData = &cb_args;
  {
    hipGraphNode_t deps[] = {dummy_node, dtoh_flag_node};
    HIP_CHECK(hipGraphAddHostNode(&host_node, graph, deps, 2, &host_params));
  }

  // Captured DtoH after host_node: always gets the barrier via captured batch
  // dispatch — used to confirm K_prod ran regardless of the fix.
  hipGraphNode_t check_node{};
  HIP_CHECK(hipGraphAddMemcpyNode1D(&check_node, graph, &host_node, 1,
                                    h_out, d_flag, sizeof(int), hipMemcpyDeviceToHost));

  hipGraphExec_t graphExec{};
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  hipStream_t launch_stream{};
  HIP_CHECK(hipStreamCreate(&launch_stream));

  for (int iter = 0; iter < 10; ++iter) {
    *h_flag = 0; *h_cb_saw = 0; *h_out = 0;
    HIP_CHECK(hipMemset(d_flag, 0, sizeof(int)));
    HIP_CHECK(hipGraphLaunch(graphExec, launch_stream));
    HIP_CHECK(hipStreamSynchronize(launch_stream));

    INFO("iter=" << iter << " h_cb_saw=" << *h_cb_saw << " h_out=" << *h_out);
    REQUIRE(*h_cb_saw == kExpected); // 0 → barrier was missing, callback fired too early
    REQUIRE(*h_out == kExpected);    // sanity: K_prod always completes before graph sync
  }

  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipStreamDestroy(launch_stream));
  HIP_CHECK(hipFree(d_flag));
  HIP_CHECK(hipHostFree(h_out));
  HIP_CHECK(hipHostFree(h_cb_saw));
  HIP_CHECK(hipHostFree(h_flag));
}

HIP_TEST_CASE(Unit_hipLaunchHostFunc_BlitDtoHHostCallbackVisibility) {
  int ticks_per_ms = 0;
#if HT_NVIDIA
  HIP_CHECK(hipDeviceGetAttribute(&ticks_per_ms, hipDeviceAttributeClockRate, 0));
#else
  HIP_CHECK(hipDeviceGetAttribute(&ticks_per_ms, hipDeviceAttributeWallClockRate, 0));
#endif
  if (ticks_per_ms == 0) {
    ticks_per_ms = 1000;
  }
  const long long kSpin = static_cast<long long>(ticks_per_ms) * 500;
  constexpr int kExpected = 1;

  int* h_flag{};
  int* h_cb_first{};
  int* h_cb_last{};
  int* h_out{};
  HIP_CHECK(hipHostMalloc(&h_flag, sizeof(int), hipHostMallocDefault));
  HIP_CHECK(hipHostMalloc(&h_cb_first, sizeof(int), hipHostMallocDefault));
  HIP_CHECK(hipHostMalloc(&h_cb_last, sizeof(int), hipHostMallocDefault));
  HIP_CHECK(hipHostMalloc(&h_out, sizeof(int), hipHostMallocDefault));

  int* d_flag{};
  HIP_CHECK(hipMalloc(&d_flag, sizeof(int)));

  hipGraph_t graph{};
  HIP_CHECK(hipGraphCreate(&graph, 0));

  hipGraphNode_t dummy_node{};
  {
    hipKernelNodeParams p{};
    p.func = reinterpret_cast<void*>(noop);
    p.gridDim = dim3(1);
    p.blockDim = dim3(1);
    HIP_CHECK(hipGraphAddKernelNode(&dummy_node, graph, nullptr, 0, &p));
  }

  hipGraphNode_t prod_node{};
  {
    long long spin = kSpin;
    void* args[] = {&d_flag, &spin};
    hipKernelNodeParams p{};
    p.func = reinterpret_cast<void*>(spin_then_set);
    p.gridDim = dim3(1);
    p.blockDim = dim3(1);
    p.kernelParams = args;
    HIP_CHECK(hipGraphAddKernelNode(&prod_node, graph, nullptr, 0, &p));
  }

  hipGraphNode_t dtoh_flag_node{};
  HIP_CHECK(hipGraphAddMemcpyNode1D(&dtoh_flag_node, graph, &prod_node, 1,
                                    h_flag, d_flag, sizeof(int), hipMemcpyDeviceToHost));

  struct CbArgs {
    int* h_flag;
    int* h_cb_first;
    int* h_cb_last;
  };
  CbArgs cb_args{h_flag, h_cb_first, h_cb_last};
  hipGraphNode_t host_node{};
  hipHostNodeParams host_params{};
  host_params.fn = [](void* ud) {
    auto* a = static_cast<CbArgs*>(ud);
    auto* flag = reinterpret_cast<volatile int*>(a->h_flag);
    int last = *flag;
    *a->h_cb_first = last;
    for (int spin = 0; spin < 1000000 && last != 1; ++spin) {
      last = *flag;
    }
    *a->h_cb_last = last;
  };
  host_params.userData = &cb_args;
  {
    hipGraphNode_t deps[] = {dummy_node, dtoh_flag_node};
    HIP_CHECK(hipGraphAddHostNode(&host_node, graph, deps, 2, &host_params));
  }

  hipGraphNode_t check_node{};
  HIP_CHECK(hipGraphAddMemcpyNode1D(&check_node, graph, &host_node, 1,
                                    h_out, d_flag, sizeof(int), hipMemcpyDeviceToHost));

  hipGraphExec_t graphExec{};
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  hipStream_t launch_stream{};
  HIP_CHECK(hipStreamCreate(&launch_stream));

  for (int iter = 0; iter < 10; ++iter) {
    *h_flag = 0;
    *h_cb_first = 0;
    *h_cb_last = 0;
    *h_out = 0;
    HIP_CHECK(hipMemset(d_flag, 0, sizeof(int)));
    HIP_CHECK(hipGraphLaunch(graphExec, launch_stream));
    HIP_CHECK(hipStreamSynchronize(launch_stream));

    const int after_sync_h_flag = *h_flag;
    INFO("iter=" << iter << " h_cb_first=" << *h_cb_first
                 << " h_cb_last=" << *h_cb_last
                 << " after_sync_h_flag=" << after_sync_h_flag
                 << " h_out=" << *h_out);
    REQUIRE(*h_out == kExpected);
    REQUIRE(after_sync_h_flag == kExpected);
    REQUIRE(*h_cb_first == kExpected);
    REQUIRE(*h_cb_last == kExpected);
  }

  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipStreamDestroy(launch_stream));
  HIP_CHECK(hipFree(d_flag));
  HIP_CHECK(hipHostFree(h_out));
  HIP_CHECK(hipHostFree(h_cb_last));
  HIP_CHECK(hipHostFree(h_cb_first));
  HIP_CHECK(hipHostFree(h_flag));
}

HIP_TEST_CASE(Unit_hipLaunchHostFunc_SdmaDtoHHostCallbackVisibilityNoProducer) {
  constexpr int kExpected = 1;

  std::vector<int> h_src(kSdmaCopyElements, kExpected);
  std::vector<int> h_flag(kSdmaCopyElements, 0);
  int* h_cb_first{};
  int* h_cb_last{};
  int* h_out{};
  HIP_CHECK(hipHostMalloc(&h_cb_first, sizeof(int), hipHostMallocDefault));
  HIP_CHECK(hipHostMalloc(&h_cb_last, sizeof(int), hipHostMallocDefault));
  HIP_CHECK(hipHostMalloc(&h_out, sizeof(int), hipHostMallocDefault));

  int* d_flag{};
  HIP_CHECK(hipMalloc(&d_flag, kSdmaCopyBytes));

  hipGraph_t graph{};
  HIP_CHECK(hipGraphCreate(&graph, 0));

  hipGraphNode_t dtoh_flag_node{};
  HIP_CHECK(hipGraphAddMemcpyNode1D(&dtoh_flag_node, graph, nullptr, 0,
                                    h_flag.data(), d_flag, kSdmaCopyBytes,
                                    hipMemcpyDeviceToHost));

  struct CbArgs {
    int* h_flag;
    int* h_cb_first;
    int* h_cb_last;
  };
  CbArgs cb_args{h_flag.data(), h_cb_first, h_cb_last};
  hipGraphNode_t host_node{};
  hipHostNodeParams host_params{};
  host_params.fn = [](void* ud) {
    auto* a = static_cast<CbArgs*>(ud);
    auto* flag = reinterpret_cast<volatile int*>(a->h_flag);
    int last = *flag;
    *a->h_cb_first = last;
    for (int spin = 0; spin < 1000000 && last != 1; ++spin) {
      last = *flag;
    }
    *a->h_cb_last = last;
  };
  host_params.userData = &cb_args;
  HIP_CHECK(hipGraphAddHostNode(&host_node, graph, &dtoh_flag_node, 1, &host_params));

  hipGraphNode_t check_node{};
  HIP_CHECK(hipGraphAddMemcpyNode1D(&check_node, graph, &host_node, 1,
                                    h_out, d_flag, sizeof(int), hipMemcpyDeviceToHost));

  hipGraphExec_t graphExec{};
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  hipStream_t launch_stream{};
  HIP_CHECK(hipStreamCreate(&launch_stream));

  for (int iter = 0; iter < 10; ++iter) {
    std::fill(h_flag.begin(), h_flag.end(), 0);
    *h_cb_first = 0;
    *h_cb_last = 0;
    *h_out = 0;
    HIP_CHECK(hipMemcpy(d_flag, h_src.data(), kSdmaCopyBytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipGraphLaunch(graphExec, launch_stream));
    HIP_CHECK(hipStreamSynchronize(launch_stream));

    const int after_sync_h_flag = h_flag[0];
    INFO("iter=" << iter << " h_cb_first=" << *h_cb_first
                 << " h_cb_last=" << *h_cb_last
                 << " after_sync_h_flag=" << after_sync_h_flag
                 << " h_out=" << *h_out);
    REQUIRE(*h_out == kExpected);
    REQUIRE(after_sync_h_flag == kExpected);
    REQUIRE(*h_cb_first == kExpected);
    REQUIRE(*h_cb_last == kExpected);
  }

  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipStreamDestroy(launch_stream));
  HIP_CHECK(hipFree(d_flag));
  HIP_CHECK(hipHostFree(h_out));
  HIP_CHECK(hipHostFree(h_cb_last));
  HIP_CHECK(hipHostFree(h_cb_first));
}

/**
 * Test Description
 * ------------------------
 *    - GPU kernel writes to hipMallocManaged memory; host node reads directly.
 *      Compare with Unit_hipLaunchHostFunc_BlitDtoHHostCallbackVisibility which
 *      uses a blit D2H copy. Both require GPU L2 flush on CPX before host read.
 *
 * Test source
 * ------------------------
 *    - catch/unit/graph/hipLaunchHostFuncWithGraph.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.3
 */
HIP_TEST_CASE(Unit_hipLaunchHostFunc_KernelWritesManagedMem_HostNodeReads) {
  int ticks_per_ms = 0;
#if HT_NVIDIA
  HIP_CHECK(hipDeviceGetAttribute(&ticks_per_ms, hipDeviceAttributeClockRate, 0));
#else
  HIP_CHECK(hipDeviceGetAttribute(&ticks_per_ms, hipDeviceAttributeWallClockRate, 0));
#endif
  if (ticks_per_ms == 0) {
    ticks_per_ms = 1000;
  }
  const long long kSpin = static_cast<long long>(ticks_per_ms) * 500;
  constexpr int kExpected = 1;

  int* d_managed{};
  HIP_CHECK(hipMallocManaged(&d_managed, sizeof(int)));

  int* h_cb_first{};
  int* h_cb_last{};
  int* h_out{};
  HIP_CHECK(hipHostMalloc(&h_cb_first, sizeof(int), hipHostMallocDefault));
  HIP_CHECK(hipHostMalloc(&h_cb_last,  sizeof(int), hipHostMallocDefault));
  HIP_CHECK(hipHostMalloc(&h_out,      sizeof(int), hipHostMallocDefault));

  hipGraph_t graph{};
  HIP_CHECK(hipGraphCreate(&graph, 0));

  hipGraphNode_t prod_node{};
  {
    long long spin = kSpin;
    void* args[] = {&d_managed, &spin};
    hipKernelNodeParams p{};
    p.func = reinterpret_cast<void*>(spin_then_set);
    p.gridDim = dim3(1);
    p.blockDim = dim3(1);
    p.kernelParams = args;
    HIP_CHECK(hipGraphAddKernelNode(&prod_node, graph, nullptr, 0, &p));
  }

  struct CbArgsMgd {
    int* d_managed;
    int* h_cb_first;
    int* h_cb_last;
  };
  CbArgsMgd cb_args{d_managed, h_cb_first, h_cb_last};
  hipGraphNode_t host_node{};
  hipHostNodeParams host_params{};
  host_params.fn = [](void* ud) {
    auto* a = static_cast<CbArgsMgd*>(ud);
    auto* managed = reinterpret_cast<volatile int*>(a->d_managed);
    int first = *managed;
    *a->h_cb_first = first;
    int last = first;
    for (int spin = 0; spin < 1000000 && last != 1; ++spin) {
      last = *managed;
    }
    *a->h_cb_last = last;
  };
  host_params.userData = &cb_args;
  {
    hipGraphNode_t deps[] = {prod_node};
    HIP_CHECK(hipGraphAddHostNode(&host_node, graph, deps, 1, &host_params));
  }

  hipGraphNode_t check_node{};
  HIP_CHECK(hipGraphAddMemcpyNode1D(&check_node, graph, &host_node, 1,
                                    h_out, d_managed, sizeof(int),
                                    hipMemcpyDefault));

  hipGraphExec_t graphExec{};
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  hipStream_t launch_stream{};
  HIP_CHECK(hipStreamCreate(&launch_stream));

  for (int iter = 0; iter < 10; ++iter) {
    *d_managed   = 0;
    *h_cb_first  = 0;
    *h_cb_last   = 0;
    *h_out       = 0;
    HIP_CHECK(hipGraphLaunch(graphExec, launch_stream));
    HIP_CHECK(hipStreamSynchronize(launch_stream));

    const int after_sync = *d_managed;
    INFO("iter=" << iter
         << " h_cb_first=" << *h_cb_first
         << " h_cb_last="  << *h_cb_last
         << " after_sync=" << after_sync
         << " h_out="      << *h_out);
    REQUIRE(*h_out      == kExpected);
    REQUIRE(after_sync  == kExpected);
    REQUIRE(*h_cb_first == kExpected);
    REQUIRE(*h_cb_last  == kExpected);
  }

  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipStreamDestroy(launch_stream));
  HIP_CHECK(hipFree(d_managed));
  HIP_CHECK(hipHostFree(h_out));
  HIP_CHECK(hipHostFree(h_cb_last));
  HIP_CHECK(hipHostFree(h_cb_first));
}

/**
 * Test Description
 * ------------------------
 *    - GPU kernel writes DIRECTLY to hipHostMalloc (pinned) memory; host node reads
 *      without a D2H copy. Compare with KernelWritesManagedMem variant.
 *
 * Test source
 * ------------------------
 *    - catch/unit/graph/hipLaunchHostFuncWithGraph.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.3
 */
HIP_TEST_CASE(Unit_hipLaunchHostFunc_KernelWritesPinnedMem_HostNodeReads) {
  int ticks_per_ms = 0;
#if HT_NVIDIA
  HIP_CHECK(hipDeviceGetAttribute(&ticks_per_ms, hipDeviceAttributeClockRate, 0));
#else
  HIP_CHECK(hipDeviceGetAttribute(&ticks_per_ms, hipDeviceAttributeWallClockRate, 0));
#endif
  if (ticks_per_ms == 0) {
    ticks_per_ms = 1000;
  }
  const long long kSpin = static_cast<long long>(ticks_per_ms) * 500;
  constexpr int kExpected = 1;

  int* h_pinned{};
  HIP_CHECK(hipHostMalloc(&h_pinned, sizeof(int), hipHostMallocDefault));

  int* h_cb_first{};
  int* h_cb_last{};
  int* h_out{};
  HIP_CHECK(hipHostMalloc(&h_cb_first, sizeof(int), hipHostMallocDefault));
  HIP_CHECK(hipHostMalloc(&h_cb_last,  sizeof(int), hipHostMallocDefault));
  HIP_CHECK(hipHostMalloc(&h_out,      sizeof(int), hipHostMallocDefault));

  hipGraph_t graph{};
  HIP_CHECK(hipGraphCreate(&graph, 0));

  hipGraphNode_t prod_node{};
  {
    long long spin = kSpin;
    void* args[] = {&h_pinned, &spin};
    hipKernelNodeParams p{};
    p.func = reinterpret_cast<void*>(spin_then_set);
    p.gridDim = dim3(1);
    p.blockDim = dim3(1);
    p.kernelParams = args;
    HIP_CHECK(hipGraphAddKernelNode(&prod_node, graph, nullptr, 0, &p));
  }

  struct CbArgsPin {
    int* h_pinned;
    int* h_cb_first;
    int* h_cb_last;
  };
  CbArgsPin cb_args{h_pinned, h_cb_first, h_cb_last};
  hipGraphNode_t host_node{};
  hipHostNodeParams host_params{};
  host_params.fn = [](void* ud) {
    auto* a = static_cast<CbArgsPin*>(ud);
    auto* pinned = reinterpret_cast<volatile int*>(a->h_pinned);
    int first = *pinned;
    *a->h_cb_first = first;
    int last = first;
    for (int spin = 0; spin < 1000000 && last != 1; ++spin) {
      last = *pinned;
    }
    *a->h_cb_last = last;
  };
  host_params.userData = &cb_args;
  {
    hipGraphNode_t deps[] = {prod_node};
    HIP_CHECK(hipGraphAddHostNode(&host_node, graph, deps, 1, &host_params));
  }

  hipGraphNode_t check_node{};
  HIP_CHECK(hipGraphAddMemcpyNode1D(&check_node, graph, &host_node, 1,
                                    h_out, h_pinned, sizeof(int),
                                    hipMemcpyHostToHost));

  hipGraphExec_t graphExec{};
  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  hipStream_t launch_stream{};
  HIP_CHECK(hipStreamCreate(&launch_stream));

  for (int iter = 0; iter < 10; ++iter) {
    *h_pinned   = 0;
    *h_cb_first = 0;
    *h_cb_last  = 0;
    *h_out      = 0;
    HIP_CHECK(hipGraphLaunch(graphExec, launch_stream));
    HIP_CHECK(hipStreamSynchronize(launch_stream));

    const int after_sync = *h_pinned;
    INFO("iter=" << iter
         << " h_cb_first=" << *h_cb_first
         << " h_cb_last="  << *h_cb_last
         << " after_sync=" << after_sync
         << " h_out="      << *h_out);
    REQUIRE(*h_out      == kExpected);
    REQUIRE(after_sync  == kExpected);
    REQUIRE(*h_cb_first == kExpected);
    REQUIRE(*h_cb_last  == kExpected);
  }

  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipStreamDestroy(launch_stream));
  HIP_CHECK(hipHostFree(h_pinned));
  HIP_CHECK(hipHostFree(h_out));
  HIP_CHECK(hipHostFree(h_cb_last));
  HIP_CHECK(hipHostFree(h_cb_first));
}

namespace {
__global__ void add_one(int* counter) { atomicAdd(counter, 1); }

void count_callback(void* callbacks) {
  static_cast<std::atomic<int>*>(callbacks)->fetch_add(1, std::memory_order_relaxed);
}

constexpr int kCallbackLaunches = 64;
}  // namespace

/**
 * Test Description
 * ------------------------
 *    - A host node joining two parallel kernel branches, followed by a kernel, launched many
 *      times: the callback must run once per launch, and every kernel must run.
 *      Sections: each launch waited on, back-to-back launches, a disabled branch kernel and an
 *      updated branch kernel.
 * Test source
 * ------------------------
 *    - unit/graph/hipLaunchHostFuncWithGraph.cc
 */
HIP_TEST_CASE(Unit_hipGraphAddHostNode_CallbackRunsEveryLaunch) {
  StreamGuard stream_guard(Streams::created);
  hipStream_t stream = stream_guard.stream();
  LinearAllocGuard<int> counter_alloc(LinearAllocs::hipMalloc, sizeof(int));
  int* counter = counter_alloc.ptr();
  HIP_CHECK(hipMemset(counter, 0, sizeof(int)));
  std::atomic<int> callbacks{0};

  hipGraph_t graph{};
  HIP_CHECK(hipGraphCreate(&graph, 0));
  void* kernel_args[] = {&counter};
  hipKernelNodeParams kernel_params{};
  kernel_params.func = reinterpret_cast<void*>(add_one);
  kernel_params.gridDim = dim3(1);
  kernel_params.blockDim = dim3(1);
  kernel_params.kernelParams = kernel_args;
  hipGraphNode_t branch_a{}, branch_b{};
  HIP_CHECK(hipGraphAddKernelNode(&branch_a, graph, nullptr, 0, &kernel_params));
  HIP_CHECK(hipGraphAddKernelNode(&branch_b, graph, nullptr, 0, &kernel_params));
  hipHostNodeParams host_params{count_callback, &callbacks};
  hipGraphNode_t branches[] = {branch_a, branch_b};
  hipGraphNode_t host_node{};
  HIP_CHECK(hipGraphAddHostNode(&host_node, graph, branches, 2, &host_params));
  hipGraphNode_t tail{};
  HIP_CHECK(hipGraphAddKernelNode(&tail, graph, &host_node, 1, &kernel_params));
  hipGraphExec_t graph_exec{};
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

  int kernels_per_launch = 3;
  bool wait_each_launch = true;
  SECTION("Each launch waited on") {}
  SECTION("Back-to-back launches") { wait_each_launch = false; }
  SECTION("Branch kernel disabled") {
    HIP_CHECK(hipGraphNodeSetEnabled(graph_exec, branch_b, 0));
    kernels_per_launch = 2;
  }
  SECTION("Branch kernel updated") {
    HIP_CHECK(hipGraphExecKernelNodeSetParams(graph_exec, branch_b, &kernel_params));
  }

  for (int launch = 1; launch <= kCallbackLaunches; ++launch) {
    HIP_CHECK(hipGraphLaunch(graph_exec, stream));
    if (wait_each_launch) {
      HIP_CHECK(hipStreamSynchronize(stream));
      INFO("launch " << launch);
      REQUIRE(callbacks.load() == launch);
    }
  }
  HIP_CHECK(hipStreamSynchronize(stream));
  REQUIRE(callbacks.load() == kCallbackLaunches);
  int kernels_run = 0;
  HIP_CHECK(hipMemcpy(&kernels_run, counter, sizeof(int), hipMemcpyDeviceToHost));
  REQUIRE(kernels_run == kernels_per_launch * kCallbackLaunches);

  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipGraphDestroy(graph));
}

/**
 * Test Description
 * ------------------------
 *    - Captures kernels forked onto a second stream and joined back, then hipLaunchHostFunc
 *      between two kernels, and launches the graph many times, each launch waited on and then
 *      back to back: the host function must run once per launch, and every kernel must run.
 * Test source
 * ------------------------
 *    - unit/graph/hipLaunchHostFuncWithGraph.cc
 */
HIP_TEST_CASE(Unit_hipLaunchHostFunc_CallbackRunsEveryLaunch) {
  StreamGuard main_stream_guard(Streams::created);
  StreamGuard side_stream_guard(Streams::created);
  hipStream_t main_stream = main_stream_guard.stream();
  hipStream_t side_stream = side_stream_guard.stream();
  LinearAllocGuard<int> counter_alloc(LinearAllocs::hipMalloc, sizeof(int));
  int* counter = counter_alloc.ptr();
  HIP_CHECK(hipMemset(counter, 0, sizeof(int)));
  std::atomic<int> callbacks{0};
  hipEvent_t fork_event{}, join_event{};
  HIP_CHECK(hipEventCreateWithFlags(&fork_event, hipEventDisableTiming));
  HIP_CHECK(hipEventCreateWithFlags(&join_event, hipEventDisableTiming));

  HIP_CHECK(hipStreamBeginCapture(main_stream, hipStreamCaptureModeGlobal));
  add_one<<<1, 1, 0, main_stream>>>(counter);
  HIP_CHECK(hipEventRecord(fork_event, main_stream));
  HIP_CHECK(hipStreamWaitEvent(side_stream, fork_event, 0));
  add_one<<<1, 1, 0, side_stream>>>(counter);
  HIP_CHECK(hipEventRecord(join_event, side_stream));
  add_one<<<1, 1, 0, main_stream>>>(counter);
  HIP_CHECK(hipStreamWaitEvent(main_stream, join_event, 0));
  HIP_CHECK(hipLaunchHostFunc(main_stream, count_callback, &callbacks));
  add_one<<<1, 1, 0, main_stream>>>(counter);
  hipGraph_t graph{};
  HIP_CHECK(hipStreamEndCapture(main_stream, &graph));
  constexpr int kKernelsPerLaunch = 4;

  hipGraphExec_t graph_exec{};
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  for (int launch = 1; launch <= kCallbackLaunches; ++launch) {
    HIP_CHECK(hipGraphLaunch(graph_exec, main_stream));
    HIP_CHECK(hipStreamSynchronize(main_stream));
    INFO("launch " << launch);
    REQUIRE(callbacks.load() == launch);
  }
  for (int launch = 0; launch < kCallbackLaunches; ++launch) {
    HIP_CHECK(hipGraphLaunch(graph_exec, main_stream));
  }
  HIP_CHECK(hipStreamSynchronize(main_stream));
  REQUIRE(callbacks.load() == 2 * kCallbackLaunches);
  int kernels_run = 0;
  HIP_CHECK(hipMemcpy(&kernels_run, counter, sizeof(int), hipMemcpyDeviceToHost));
  REQUIRE(kernels_run == 2 * kKernelsPerLaunch * kCallbackLaunches);

  HIP_CHECK(hipGraphExecDestroy(graph_exec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipEventDestroy(join_event));
  HIP_CHECK(hipEventDestroy(fork_event));
}

/**
 * End doxygen group GraphTest.
 * @}
 */
