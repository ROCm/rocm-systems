/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "mempool_common.hh"

#include <limits>

#pragma clang diagnostic ignored "-Wunused-parameter"

static bool thread_results[NUMBER_OF_THREADS];
static const auto NUM_ELM = isQuickLevel() ? (64 * 1024) : (1024 * 1024);
static constexpr int streamPerAsic = 2;

/**
 * @addtogroup hipMallocAsync hipMallocAsync
 * @{
 * @ingroup StreamOTest
 * `hipMallocAsync(void** dev_ptr, size_t size, hipStream_t stream)`
 * - Allocates memory with stream ordered semantics
 */

/**
 * Test Description
 * ------------------------
 *  - Basic test to verify proper allocation and stream ordering of hipMallocAsync when one
 * memory allocation is performed.
 * Test source
 * ------------------------
 *  - /unit/memory/hipMallocAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.2
 */
HIP_TEST_CASE(Unit_hipMallocAsync_Basic_OneAlloc) {
  MallocMemPoolAsync_OneAlloc(
      [](void** dev_ptr, size_t size, hipMemPool_t mem_pool, hipStream_t stream) {
        return hipMallocAsync(dev_ptr, size, stream);
      },
      MemPools::dev_default);
}

/**
 * Test Description
 * ------------------------
 *  - Basic test to verify proper allocation and stream ordering of hipMallocAsync when two
 * memory allocations are performed.
 * Test source
 * ------------------------
 *  - /unit/memory/hipMallocAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.2
 */
HIP_TEST_CASE(Unit_hipMallocAsync_Basic_TwoAllocs) {
  MallocMemPoolAsync_TwoAllocs(
      [](void** dev_ptr, size_t size, hipMemPool_t mem_pool, hipStream_t stream) {
        return hipMallocAsync(dev_ptr, size, stream);
      },
      MemPools::dev_default);
}

/**
 * Test Description
 * ------------------------
 *  - Basic test to verify that memory allocated with hipMallocAsync can be properly reused.
 * Test source
 * ------------------------
 *  - /unit/memory/hipMallocAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.2
 */
HIP_TEST_CASE(Unit_hipMallocAsync_Basic_Reuse) {
  MallocMemPoolAsync_Reuse([](void** dev_ptr, size_t size, hipMemPool_t mem_pool,
                              hipStream_t stream) { return hipMallocAsync(dev_ptr, size, stream); },
                           MemPools::dev_default);
}


/**
 * Test Description
 * ------------------------
 *  - Test to verify hipMallocAsync behavior with invalid arguments:
 *    -# Nullptr dev_ptr
 *    -# Invalid stream handle
 *    -# Size is max size_t
 *
 * Test source
 * ------------------------
 *  - /unit/memory/hipMallocAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.2
 */
HIP_TEST_CASE(Unit_hipMallocAsync_Negative_Parameters) {
  int device_id = 0;
  HIP_CHECK(hipSetDevice(device_id));
  checkMempoolSupported(0)

      int* p = nullptr;
  size_t max_size = std::numeric_limits<size_t>::max();
  size_t alloc_size = 1024;
  MemPoolGuard mempool(MemPools::dev_default, device_id);
  StreamGuard stream(Streams::created);

  SECTION("dev_ptr is nullptr") {
    HIP_CHECK_ERROR(hipMallocAsync(nullptr, alloc_size, stream.stream()), hipErrorInvalidValue);
  }

  SECTION("Size is max size_t") {
    HIP_CHECK_ERROR(hipMallocAsync(reinterpret_cast<void**>(&p), max_size, stream.stream()),
                    hipErrorOutOfMemory);
  }
}

/**
 * Common function to allocate memory using hipMallocAsync API through a stream,
 * launch kernel and perform vectorADD and validate results. Free memory using
 * hipFreeAsync.
 */
static bool checkMallocAsync(hipStream_t stream, bool threadSafe = false) {
  streamMemAllocTest testObj(NUM_ELM, threadSafe);
  // Create host buffer with test data.
  testObj.createHostBufferWithData();
  // Allocate device memory.
  testObj.allocFromDefMempool(stream);
  // Transfer data to it asyncronously on stream.
  testObj.transferToMempool(stream);
  // Execute kernel and transfer result back to host asynchronously on stream.
  testObj.runKernel(stream);
  testObj.transferFromMempool(stream);
  // Free Buffer Asynchronously on stream.
  testObj.freeDevBuf(stream);
  bool res = true;
  if (threadSafe) {
    // Sync without the *_THREAD macro (this is a bool-returning function, so the
    // macro's bare return would not compile); fold the status into the result.
    res = (hipStreamSynchronize(stream) == hipSuccess);
    // verify and validate without Catch2 macros (executed on worker thread)
    res = res && testObj.validateResultThreadSafe();
  } else {
    HIP_CHECK(hipStreamSynchronize(stream));
    // verify and validate
    REQUIRE(true == testObj.validateResult());
  }
  // Destroy resources
  testObj.freeHostBuf();
  return res;
}

/**
 * Test Description
 * ------------------------
 *    - Test case to perform basic scenario.
 * ------------------------
 *    - catch\unit\memory\hipMallocAsync.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.2
 */
HIP_TEST_CASE(Unit_hipMallocAsync_basic) {
  checkMempoolSupported(0);
  // create a stream
  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  REQUIRE(true == checkMallocAsync(stream));
  HIP_CHECK(hipStreamDestroy(stream));
}

/**
 * Test Description
 * ------------------------
 *    - Test case to perform multi stream, allocate memory using
 * hipMallocAsync API for a stream1 and stream2, launch kernel and
 * perform vectorADD, synchronize stream1 and stream2 and validate
 * results. Free memory using hipFreeAsync.
 * ------------------------
 *    - catch\unit\memory\hipMallocAsync.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.2
 */
HIP_TEST_CASE(Unit_hipMallocAsync_Multistream_Concurrent) {
  checkMempoolSupported(0) streamMemAllocTest testObj1(NUM_ELM), testObj2(NUM_ELM);
  // create multiple streams
  hipStream_t stream1, stream2;
  HIP_CHECK(hipStreamCreate(&stream1));
  HIP_CHECK(hipStreamCreate(&stream2));
  // Create host buffer with test data.
  testObj1.createHostBufferWithData();
  testObj2.createHostBufferWithData();
  // Allocate device memory and transfer data to it asyncronously on streams.
  testObj1.allocFromDefMempool(stream1);
  testObj2.allocFromDefMempool(stream2);
  testObj1.transferToMempool(stream1);
  testObj2.transferToMempool(stream2);
  // Execute kernel and transfer result back to host asynchronously on streams.
  testObj1.runKernel(stream1);
  testObj2.runKernel(stream2);
  testObj1.transferFromMempool(stream1);
  testObj2.transferFromMempool(stream2);
  // Free Buffer Asynchronously on streams.
  testObj1.freeDevBuf(stream1);
  testObj2.freeDevBuf(stream2);
  // synchronize both stream1 and stream2
  HIP_CHECK(hipStreamSynchronize(stream1));
  HIP_CHECK(hipStreamSynchronize(stream2));
  // verify and validate
  REQUIRE(true == testObj1.validateResult());
  REQUIRE(true == testObj2.validateResult());
  // Destroy resources
  HIP_CHECK(hipStreamDestroy(stream1));
  HIP_CHECK(hipStreamDestroy(stream2));
  testObj1.freeHostBuf();
  testObj2.freeHostBuf();
}

/**
 * Test Description
 * ------------------------
 *    - Allocate memory using hipMallocAsync API through stream1 and record event1,
 * allocate event1 to stream2 and put stream2 to wait, launch kernel through
 * stream2 and perform vectorADD and validate results. Free memory using hipFreeAsync.
 * ------------------------
 *    - catch\unit\memory\hipMallocAsync.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.2
 */
HIP_TEST_CASE(Unit_hipMallocAsync_StreamEvent_CrissCross) {
  checkMempoolSupported(0) streamMemAllocTest testObj1(NUM_ELM), testObj2(NUM_ELM);
  // create two streams.
  hipStream_t stream1, stream2;
  HIP_CHECK(hipStreamCreate(&stream1));
  HIP_CHECK(hipStreamCreate(&stream2));
  // create an event
  hipEvent_t event1 = nullptr, event2 = nullptr;
  HIP_CHECK(hipEventCreate(&event1));
  HIP_CHECK(hipEventCreate(&event2));
  // Create host buffer with test data.
  testObj1.createHostBufferWithData();
  testObj2.createHostBufferWithData();
  // Allocate device memory and transfer data to it asyncronously on streams.
  testObj1.allocFromDefMempool(stream1);
  testObj2.allocFromDefMempool(stream2);
  testObj1.transferToMempool(stream1);
  testObj2.transferToMempool(stream2);
  // create event record
  HIP_CHECK(hipEventRecord(event1, stream1));
  HIP_CHECK(hipEventRecord(event2, stream2));
  HIP_CHECK(hipStreamWaitEvent(stream2, event1, 0));
  HIP_CHECK(hipStreamWaitEvent(stream1, event2, 0));
  // Execute kernel and transfer result back to host asynchronously on streams.
  testObj1.runKernel(stream2);
  testObj2.runKernel(stream1);
  testObj1.transferFromMempool(stream2);
  testObj2.transferFromMempool(stream1);
  // Free Buffer Asynchronously on streams.
  testObj1.freeDevBuf(stream2);
  testObj2.freeDevBuf(stream1);
  // Wait for stream2.
  HIP_CHECK(hipStreamSynchronize(stream2));
  HIP_CHECK(hipStreamSynchronize(stream1));
  // verify and validate
  REQUIRE(true == testObj1.validateResult());
  REQUIRE(true == testObj2.validateResult());
  // Destroy resources
  HIP_CHECK(hipStreamDestroy(stream1));
  HIP_CHECK(hipStreamDestroy(stream2));
  HIP_CHECK(hipEventDestroy(event1));
  HIP_CHECK(hipEventDestroy(event2));
  testObj1.freeHostBuf();
  testObj2.freeHostBuf();
}

/**
 * Test Description
 * ------------------------
 *    - Test case to perform multi device scenario, get number of devices available
 * and call checkMallocAsync function for each device available.
 * ------------------------
 *    - catch\unit\memory\hipMallocAsync.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.2
 */
HIP_TEST_CASE(Unit_hipMallocAsync_Multidevice) {
  int num_devices;
  HIP_CHECK(hipGetDeviceCount(&num_devices));
  for (int i = 0; i < num_devices; i++) {
    checkMempoolSupported(i) HIP_CHECK(hipSetDevice(i));
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    REQUIRE(true == checkMallocAsync(stream));
    HIP_CHECK(hipStreamDestroy(stream));
  }
}

/**
 * Test Description
 * ------------------------
 *    - Queue the following commands hipMallocAsync, transfer data
 * to it asynchrously, launch Kernel, transfer results back to host
 * asynchronously and free buffer async in streams across all GPUs.
 * The execution in of the queued commands must happen concurrently.
 * ------------------------
 *    - catch\unit\memory\hipMallocAsync.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.2
 */
#if HT_AMD
static void threadQAsyncCommands(streamMemAllocTest* testObj, hipStream_t strm, int idx) {
  HIP_CHECK_THREAD(hipSetDevice(idx));
  // Create host buffer with test data.
  testObj->createHostBufferWithData();
  // Allocate device memory and transfer data to it asyncronously on stream.
  testObj->allocFromDefMempool(strm);
  testObj->transferToMempool(strm);
  // Execute kernel and transfer result back to host asynchronously on stream.
  testObj->runKernel(strm);
  testObj->transferFromMempool(strm);
  // Free Buffer Asynchronously on stream.
  testObj->freeDevBuf(strm);
}

HIP_TEST_CASE(Unit_hipMallocAsync_Multidevice_Concurrent) {
  int num_devices;
  HIP_CHECK(hipGetDeviceCount(&num_devices));
  checkIfMultiDev(num_devices) hipStream_t* stream_buf = new hipStream_t[num_devices];
  std::vector<streamMemAllocTest*> tesObjBuf;
  // Allocate resources in each device
  for (int idx = 0; idx < num_devices; idx++) {
    checkMempoolSupported(idx) HIP_CHECK(hipSetDevice(idx));
    HIP_CHECK(hipStreamCreate(&stream_buf[idx]));
    streamMemAllocTest* testObj = new streamMemAllocTest(NUM_ELM, true);
    tesObjBuf.push_back(testObj);
  }
  // Queue commands in each device
  for (int idx = 0; idx < num_devices; idx++) {
    HIP_CHECK(hipSetDevice(idx));
    std::thread test(threadQAsyncCommands, tesObjBuf[idx], stream_buf[idx], idx);
    test.join();
  }
  HIP_CHECK_THREAD_FINALIZE();
  // Wait for the streams
  for (int idx = 0; idx < num_devices; idx++) {
    HIP_CHECK(hipSetDevice(idx));
    HIP_CHECK(hipStreamSynchronize(stream_buf[idx]));
    // verify and validate
    REQUIRE(true == tesObjBuf[idx]->validateResult());
  }
  // Deallocate resources in each device
  for (int idx = 0; idx < num_devices; idx++) {
    HIP_CHECK(hipSetDevice(idx));
    // Destroy resources
    tesObjBuf[idx]->freeHostBuf();
    HIP_CHECK(hipStreamDestroy(stream_buf[idx]));
    delete tesObjBuf[idx];
  }
  delete[] stream_buf;
}

/**
 * Test Description
 * ------------------------
 *    - Queue the following commands hipMallocAsync, transfer data
 * to it asynchrously, launch Kernel, transfer results back to host
 * asynchronously and free buffer async in streams across all GPUs
 * using multiple streams per GPU.
 * ------------------------
 *    - catch\unit\memory\hipMallocAsync.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.2
 */
HIP_TEST_CASE(Unit_hipMallocAsync_Multidevice_MultiStream) {
  int num_devices;
  HIP_CHECK(hipGetDeviceCount(&num_devices));
  checkIfMultiDev(num_devices)
      // 2 stream per ASIC
      hipStream_t* stream_buf = new hipStream_t[streamPerAsic * num_devices];
  std::vector<streamMemAllocTest*> tesObjBuf;
  // Allocate resources in each device
  for (int idx = 0; idx < num_devices; idx++) {
    checkMempoolSupported(idx) HIP_CHECK(hipSetDevice(idx));
    HIP_CHECK(hipStreamCreate(&stream_buf[streamPerAsic * idx]));
    HIP_CHECK(hipStreamCreate(&stream_buf[streamPerAsic * idx + 1]));
    streamMemAllocTest* testObj1 = new streamMemAllocTest(NUM_ELM, true);
    tesObjBuf.push_back(testObj1);
    streamMemAllocTest* testObj2 = new streamMemAllocTest(NUM_ELM, true);
    tesObjBuf.push_back(testObj2);
  }
  // Queue commands in each device
  for (int idx = 0; idx < num_devices; idx++) {
    HIP_CHECK(hipSetDevice(idx));
    std::thread test1(threadQAsyncCommands, tesObjBuf[streamPerAsic * idx],
                      stream_buf[streamPerAsic * idx], idx);
    std::thread test2(threadQAsyncCommands, tesObjBuf[streamPerAsic * idx + 1],
                      stream_buf[streamPerAsic * idx + 1], idx);
    test1.join();
    test2.join();
  }
  HIP_CHECK_THREAD_FINALIZE();
  // Wait for the streams
  for (int idx = 0; idx < num_devices; idx++) {
    HIP_CHECK(hipSetDevice(idx));
    HIP_CHECK(hipStreamSynchronize(stream_buf[streamPerAsic * idx]));
    HIP_CHECK(hipStreamSynchronize(stream_buf[streamPerAsic * idx + 1]));
    // verify and validate
    REQUIRE(true == tesObjBuf[streamPerAsic * idx]->validateResult());
    REQUIRE(true == tesObjBuf[streamPerAsic * idx + 1]->validateResult());
  }
  // Deallocate resources in each device
  for (int idx = 0; idx < num_devices; idx++) {
    HIP_CHECK(hipSetDevice(idx));
    HIP_CHECK(hipStreamDestroy(stream_buf[streamPerAsic * idx]));
    HIP_CHECK(hipStreamDestroy(stream_buf[streamPerAsic * idx + 1]));
    delete tesObjBuf[streamPerAsic * idx];
    delete tesObjBuf[streamPerAsic * idx + 1];
  }
  delete[] stream_buf;
}
#endif
/**
 * Test Description
 * ------------------------
 *    - Assign device memory using hipMalloc, launch kernel and perform
 * vector square and validate. Free memory using hipFreeAsync API.
 * ------------------------
 *    - catch\unit\memory\hipMallocAsync.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.2
 */
HIP_TEST_CASE(Unit_hipMallocAsync_ByUsinghipMalloc) {
  checkMempoolSupported(0) size_t byte_size = NUM_ELM * sizeof(float);
  // create a stream
  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  float *A_h, *C_h;
  float *A_d, *C_d;
  // assign memory to host pointers
  A_h = reinterpret_cast<float*>(malloc(byte_size));
  C_h = reinterpret_cast<float*>(malloc(byte_size));
  // set data to host
  for (int i = 0; i < NUM_ELM; i++) {
    A_h[i] = 7.0f;
    C_h[i] = 0;
  }
  // assign memory to device pointers
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&A_d), byte_size));
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&C_d), byte_size));
  HIP_CHECK(hipMemcpyAsync(A_d, A_h, byte_size, hipMemcpyHostToDevice, stream));
  hipLaunchKernelGGL(HipTest::vector_square, dim3(NUM_ELM / THREADS_PER_BLOCK),
                     dim3(THREADS_PER_BLOCK), 0, stream, static_cast<const float*>(A_d), C_d,
                     NUM_ELM);
  HIP_CHECK(hipMemcpyAsync(C_h, C_d, byte_size, hipMemcpyDeviceToHost, stream));
  HIP_CHECK(hipFreeAsync(reinterpret_cast<void*>(A_d), stream));
  HIP_CHECK(hipFreeAsync(reinterpret_cast<void*>(C_d), stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  // verify and validate
  for (int i = 0; i < NUM_ELM; i++) {
    REQUIRE(C_h[i] == (A_h[i] * A_h[i]));
  }
  HIP_CHECK(hipStreamDestroy(stream));
  free(A_h);
  free(C_h);
}

/**
 * Test Description
 * ------------------------
 *    - Assign device memory using hipMallocAsync, launch kernel and perform
 * vector square and validate. Free memory using hipFree API.
 * ------------------------
 *    - catch\unit\memory\hipMallocAsync.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.2
 */
HIP_TEST_CASE(Unit_hipMallocAsync_ByUsinghipFree) {
  size_t byte_size = NUM_ELM * sizeof(float);
  checkMempoolSupported(0)
      // create a stream
      hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  float *A_h, *C_h;
  float *A_d, *C_d;
  // assign memory to host pointers
  A_h = reinterpret_cast<float*>(malloc(byte_size));
  C_h = reinterpret_cast<float*>(malloc(byte_size));
  // set data to host
  for (int i = 0; i < NUM_ELM; i++) {
    A_h[i] = 5.0f;
    C_h[i] = 0;
  }
  // assign memory to device pointers
  HIP_CHECK(hipMallocAsync(reinterpret_cast<void**>(&A_d), byte_size, stream));
  HIP_CHECK(hipMallocAsync(reinterpret_cast<void**>(&C_d), byte_size, stream));
  HIP_CHECK(hipMemcpyAsync(A_d, A_h, byte_size, hipMemcpyHostToDevice, stream));
  hipLaunchKernelGGL(HipTest::vector_square, dim3(NUM_ELM / THREADS_PER_BLOCK),
                     dim3(THREADS_PER_BLOCK), 0, stream, static_cast<const float*>(A_d), C_d,
                     NUM_ELM);
  HIP_CHECK(hipMemcpyAsync(C_h, C_d, byte_size, hipMemcpyDeviceToHost, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  HIP_CHECK(hipFree(reinterpret_cast<void*>(A_d)));
  HIP_CHECK(hipFree(reinterpret_cast<void*>(C_d)));
  // verify and validate
  for (int i = 0; i < NUM_ELM; i++) {
    REQUIRE(C_h[i] == (A_h[i] * A_h[i]));
  }
  HIP_CHECK(hipStreamDestroy(stream));
  free(A_h);
  free(C_h);
}

/**
 * Test Description
 * ------------------------
 *    - Test case to check hipMallocAsync allocation and usage in multiple
 * threads. Each thread will use a local stream.
 * ------------------------
 *    - catch\unit\memory\hipMallocAsync.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.2
 */
static void threadTestLocalStream(int threadNum) {
  hipStream_t stream;
  HIP_CHECK_THREAD(hipStreamCreate(&stream));
  thread_results[threadNum] = checkMallocAsync(stream, true);
  HIP_CHECK_THREAD(hipStreamDestroy(stream));
}

static bool testhipMallocAsyncMThreadLocalStrm() {
  std::vector<std::thread> tests;
  // Spawn the test threads
  for (int idx = 0; idx < NUMBER_OF_THREADS; idx++) {
    thread_results[idx] = false;
    tests.push_back(std::thread(threadTestLocalStream, idx));
  }
  // Wait for all threads to complete
  for (std::thread& t : tests) {
    t.join();
  }
  HIP_CHECK_THREAD_FINALIZE();
  // Wait for thread
  bool status = true;
  for (int idx = 0; idx < NUMBER_OF_THREADS; idx++) {
    status = status & thread_results[idx];
  }
  return status;
}

HIP_TEST_CASE(Unit_hipMallocAsync_MThread_ThreadLocalStream) {
  checkMempoolSupported(0) REQUIRE(true == testhipMallocAsyncMThreadLocalStrm());
}

/**
 * Test Description
 * ------------------------
 *    - Test case to check hipMallocAsync allocation and usage in multiple
 * threads. Threads will use a common shared stream.
 * ------------------------
 *    - catch\unit\memory\hipMallocAsync.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.2
 */
static void threadTestCommonStream(int threadNum, hipStream_t stream) {
  thread_results[threadNum] = checkMallocAsync(stream, true);
}

static bool testhipMallocAsyncMThreadLocalStrm(hipStream_t stream) {
  std::vector<std::thread> tests;
  // Spawn the test threads
  for (int idx = 0; idx < NUMBER_OF_THREADS; idx++) {
    thread_results[idx] = false;
    tests.push_back(std::thread(threadTestCommonStream, idx, stream));
  }
  // Wait for all threads to complete
  for (std::thread& t : tests) {
    t.join();
  }
  HIP_CHECK_THREAD_FINALIZE();
  // Wait for thread
  bool status = true;
  for (int idx = 0; idx < NUMBER_OF_THREADS; idx++) {
    status = status & thread_results[idx];
  }
  return status;
}

HIP_TEST_CASE(Unit_hipMallocAsync_MThread_ThreadSharedStream) {
  checkMempoolSupported(0) hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  REQUIRE(true == testhipMallocAsyncMThreadLocalStrm(stream));
  HIP_CHECK(hipStreamDestroy(stream));
}

/**
 * Test Description
 * ------------------------
 *    - Test case to check MallocAsync functionality on user created stream,
 * null stream and hipstreamperthread concurrently. launch kernel and wait
 * for all streams to complete and validate results.
 * ------------------------
 *    - catch\unit\memory\hipMallocAsync.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 6.2
 */
HIP_TEST_CASE(Unit_hipMallocAsync_DefaultStreams_Concurrent) {
  checkMempoolSupported(0) streamMemAllocTest testObj[3] = {
      streamMemAllocTest(NUM_ELM), streamMemAllocTest(NUM_ELM), streamMemAllocTest(NUM_ELM)};
  // create multiple streams
  hipStream_t stream[3];
  HIP_CHECK(hipStreamCreate(&stream[0]));
  stream[1] = 0;  // Null stream
  stream[2] = hipStreamPerThread;
  // Queue operations on the 3 streams
  for (int idx = 0; idx < 3; idx++) {
    // Create host buffer with test data.
    testObj[idx].createHostBufferWithData();
    // Allocate device memory and transfer data to it asyncronously on stream.
    testObj[idx].allocFromDefMempool(stream[idx]);
    testObj[idx].transferToMempool(stream[idx]);
    // Execute kernel and transfer result back to host asynchronously on stream.
    testObj[idx].runKernel(stream[idx]);
    testObj[idx].transferFromMempool(stream[idx]);
    // Free Buffer Asynchronously on stream.
    testObj[idx].freeDevBuf(stream[idx]);
  }
  // Wait for the 3 streams
  for (int idx = 0; idx < 3; idx++) {
    HIP_CHECK(hipStreamSynchronize(stream[idx]));
    // verify and validate
    REQUIRE(true == testObj[idx].validateResult());
    // Destroy resources
    testObj[idx].freeHostBuf();
  }
  HIP_CHECK(hipStreamDestroy(stream[0]));
}

static __global__ void fillWordPattern(uint32_t* words, size_t num_words) {
  for (size_t word_idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       word_idx < num_words; word_idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    words[word_idx] = static_cast<uint32_t>(word_idx) * 2654435761u;
  }
}

static uint8_t expectedPatternByte(size_t byte_offset) {
  uint32_t word = static_cast<uint32_t>(byte_offset / sizeof(uint32_t)) * 2654435761u;
  return static_cast<uint8_t>(word >> (8 * (byte_offset % sizeof(uint32_t))));
}

// Frees a hipMallocAsync allocation on its stream and waits for the free on destruction.
class AsyncAllocGuard {
 public:
  AsyncAllocGuard(size_t size, hipStream_t stream) : stream_{stream} {
    HIP_CHECK(hipMallocAsync(&ptr_, size, stream_));
  }
  AsyncAllocGuard(const AsyncAllocGuard&) = delete;
  AsyncAllocGuard& operator=(const AsyncAllocGuard&) = delete;

  ~AsyncAllocGuard() {
    static_cast<void>(hipFreeAsync(ptr_, stream_));
    static_cast<void>(hipStreamSynchronize(stream_));
  }

  void* ptr() const { return ptr_; }

 private:
  void* ptr_ = nullptr;
  hipStream_t stream_;
};

/**
 * Test Description
 * ------------------------
 *    - Allocate a large buffer with hipMallocAsync, then copy a 2D region out of it with
 * hipMemcpy2DAsync (device to device), starting at an offset inside the allocation.
 * The pointer inside the allocation must resolve to the whole allocation, so copies that
 * reach past the first 128 MiB of a pool allocation succeed and return the right data.
 * ------------------------
 *    - catch\unit\memory\hipMallocAsync.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipMallocAsync_InteriorPointer_Memcpy2DAsync) {
  checkMempoolSupported(0)

  struct CopyCase {
    size_t pool_bytes;
    size_t src_offset;
    size_t src_pitch;
    size_t width_bytes;
    size_t height_rows;
  };
  constexpr size_t kMiB = 1 << 20;
  const CopyCase copy_cases[] = {
      {560 * kMiB, 160 * kMiB, 40960, 40000, 10000},
      {560 * kMiB, 0, 40960, 40000, 10000},
      {400 * kMiB, 0, 40960, 40000, 10000},
      {560 * kMiB, 160 * kMiB, 40960, 40000, 1000},
      {64 * kMiB, 4 * kMiB, 4096, 4000, 1000},
  };

  StreamGuard stream_guard(Streams::created);
  const hipStream_t stream = stream_guard.stream();
  for (const auto& copy_case : copy_cases) {
    INFO("pool_bytes " << copy_case.pool_bytes << " src_offset " << copy_case.src_offset
                       << " src_pitch " << copy_case.src_pitch << " width_bytes "
                       << copy_case.width_bytes << " height_rows " << copy_case.height_rows);
    LinearAllocGuard<char> dst_alloc(LinearAllocs::hipMalloc,
                                     copy_case.width_bytes * copy_case.height_rows);
    AsyncAllocGuard pool_alloc(copy_case.pool_bytes, stream);
    void* pool_ptr = pool_alloc.ptr();
    char* dst_ptr = dst_alloc.ptr();
    char* src_ptr = static_cast<char*>(pool_ptr) + copy_case.src_offset;

    hipLaunchKernelGGL(fillWordPattern, dim3(1024), dim3(256), 0, stream,
                       static_cast<uint32_t*>(pool_ptr), copy_case.pool_bytes / sizeof(uint32_t));
    HIP_CHECK(hipGetLastError());

    hipDeviceptr_t range_base;
    size_t range_bytes = 0;
    HIP_CHECK(hipMemGetAddressRange(&range_base, &range_bytes,
                                    reinterpret_cast<hipDeviceptr_t>(src_ptr)));
    REQUIRE(reinterpret_cast<hipDeviceptr_t>(pool_ptr) == range_base);
    REQUIRE(range_bytes == copy_case.pool_bytes);

    HIP_CHECK(hipMemcpy2DAsync(dst_ptr, copy_case.width_bytes, src_ptr, copy_case.src_pitch,
                               copy_case.width_bytes, copy_case.height_rows,
                               hipMemcpyDeviceToDevice, stream));

    const size_t checked_rows[] = {0, copy_case.height_rows / 2, copy_case.height_rows - 1};
    std::vector<uint8_t> row_host(copy_case.width_bytes);
    for (size_t row_idx : checked_rows) {
      HIP_CHECK(hipMemcpyAsync(row_host.data(), dst_ptr + row_idx * copy_case.width_bytes,
                               copy_case.width_bytes, hipMemcpyDeviceToHost, stream));
      HIP_CHECK(hipStreamSynchronize(stream));
      const size_t row_offset = copy_case.src_offset + row_idx * copy_case.src_pitch;
      size_t num_mismatches = 0;
      for (size_t byte_idx = 0; byte_idx < copy_case.width_bytes; ++byte_idx) {
        num_mismatches += row_host[byte_idx] != expectedPatternByte(row_offset + byte_idx);
      }
      INFO("row " << row_idx);
      REQUIRE(num_mismatches == 0);
    }
  }
}

// Fills every element of ptr[0..n) with val.
static __global__ void fill_int_kernel(int* ptr, int val, size_t n) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    ptr[i] = val;
  }
}

/**
 * Test Description
 * ------------------------
 *  - Allocate pool memory on device 1 with hipMallocAsync BEFORE enabling peer access from
 *    device 0.  Then enable peer access (device 0 -> device 1) and launch a kernel on device 0
 *    that writes a known value into every element.  hipDeviceSynchronize must succeed and
 *    device 1 must read back the written value from every element.
 *    Without the peer-box batch fix, device 0's kernel causes hipErrorIllegalAddress on sync.
 * Test source
 * ------------------------
 *  - /unit/memory/hipMallocAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.2
 */
HIP_TEST_CASE(Unit_hipMallocAsync_PeerKernelWritesPoolMemoryAfterEnable) {
  if (HipTest::getDeviceCount() < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }
  int can_access_peer = 0;
  HIP_CHECK(hipDeviceCanAccessPeer(&can_access_peer, 0, 1));
  if (!can_access_peer) {
    HIP_SKIP_TEST(HipTest::SkipReason::kPeerAccessUnavailable);
  }
  checkMempoolSupported(1)

  // Ensure peer access 0->1 is off so a prior test cannot make this one pass.
  HIP_CHECK(hipSetDevice(0));
  { hipError_t e = hipDeviceDisablePeerAccess(1);
    if (e != hipSuccess && e != hipErrorPeerAccessNotEnabled) HIP_CHECK(e);
    static_cast<void>(hipGetLastError()); }
  // Restore device 0 on scope exit (also fires if a REQUIRE throws).
  struct DevGuard { ~DevGuard() { static_cast<void>(hipSetDevice(0)); } } dg;

  constexpr size_t n = 1u << 18;  // 256 K ints
  constexpr int kValue = 0x5A5A5A5A;

  // --- device 1: allocate pool memory and memset to 0 ---
  HIP_CHECK(hipSetDevice(1));
  StreamGuard sg1(Streams::created);
  int* pool_ptr = nullptr;
  HIP_CHECK(hipMallocAsync(reinterpret_cast<void**>(&pool_ptr), n * sizeof(int), sg1.stream()));
  HIP_CHECK(hipMemsetAsync(pool_ptr, 0, n * sizeof(int), sg1.stream()));
  HIP_CHECK(hipStreamSynchronize(sg1.stream()));

  // Guard that frees the pool allocation even if a REQUIRE throws.
  struct PoolFreeGuard {
    int** ptr;
    hipStream_t stream;
    ~PoolFreeGuard() {
      if (*ptr) {
        static_cast<void>(hipFreeAsync(*ptr, stream));
        static_cast<void>(hipStreamSynchronize(stream));
      }
    }
  } pfg{&pool_ptr, sg1.stream()};

  // --- device 0: enable peer access, then write into device-1 pool memory ---
  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipDeviceEnablePeerAccess(1, 0));
  // Guard disables peer access and restores device 0 even if a REQUIRE throws.
  struct PeerGuard {
    ~PeerGuard() {
      static_cast<void>(hipSetDevice(0));
      static_cast<void>(hipDeviceDisablePeerAccess(1));
    }
  } pg;

  StreamGuard sg0(Streams::created);
  hipLaunchKernelGGL(fill_int_kernel, dim3(256), dim3(256), 0, sg0.stream(),
                     pool_ptr, kValue, n);
  HIP_CHECK(hipGetLastError());
  // On CRUX master this sync returns hipErrorIllegalAddress because pool_ptr
  // was not registered in device 0's peer-box when it was allocated.
  HIP_CHECK(hipDeviceSynchronize());

  // --- device 1: read back and verify ---
  HIP_CHECK(hipSetDevice(1));
  std::vector<int> host(n);
  HIP_CHECK(hipMemcpy(host.data(), pool_ptr, n * sizeof(int), hipMemcpyDeviceToHost));
  for (size_t i = 0; i < n; ++i) {
    REQUIRE(host[i] == kValue);
  }
}

/**
 * Test Description
 * ------------------------
 *  - Verifies that hipMallocAsync and hipFreeAsync on the null or legacy stream do not crash
 *    (SIGSEGV) when another blocking stream is capturing. The null/legacy stream is not in
 *    capture mode, so the call must return an error code, not dereference a null pointer.
 *    Regression test for ROCM-36536.
 * Test source
 * ------------------------
 *  - /unit/memory/hipMallocAsync.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.2
 */
HIP_TEST_CASE(Unit_hipMallocAsync_NullStream_WhileOtherStreamCaptures_NoSegfault) {
  checkMempoolSupported(0)

  hipStream_t capture_stream;
  HIP_CHECK(hipStreamCreate(&capture_stream));

  // Pre-allocate before capture: hipMalloc itself is blocked in Global capture mode.
  void* pre = nullptr;
  HIP_CHECK(hipMalloc(&pre, 1024));

  // Global mode is required: Relaxed mode does not set StreamCaptureBlocking(), so the
  // null-pointer guard in hipMallocAsync/hipFreeAsync would never be reached.
  HIP_CHECK(hipStreamBeginCapture(capture_stream, hipStreamCaptureModeGlobal));

  SECTION("hipMallocAsync on null stream") {
    void* ptr = nullptr;
    hipError_t r = hipMallocAsync(&ptr, 1024, nullptr);
    // Must not crash (SIGSEGV). Error or success are both acceptable.
    INFO("hipMallocAsync(null) returned: " << hipGetErrorString(r));
    // Use CHECK (not REQUIRE) so cleanup at the end of the test always runs even on failure.
    CHECK((r == hipSuccess || r == hipErrorStreamCaptureUnsupported ||
           r == hipErrorStreamCaptureImplicit));
    if (r == hipSuccess) HIP_CHECK(hipFreeAsync(ptr, nullptr));
  }

  SECTION("hipMallocAsync on legacy stream") {
    void* ptr = nullptr;
    hipError_t r = hipMallocAsync(&ptr, 1024, hipStreamLegacy);
    INFO("hipMallocAsync(legacy) returned: " << hipGetErrorString(r));
    CHECK((r == hipSuccess || r == hipErrorStreamCaptureUnsupported ||
           r == hipErrorStreamCaptureImplicit));
    if (r == hipSuccess) HIP_CHECK(hipFreeAsync(ptr, hipStreamLegacy));
  }

  SECTION("hipFreeAsync on null stream") {
    hipError_t r = hipFreeAsync(pre, nullptr);
    INFO("hipFreeAsync(null) returned: " << hipGetErrorString(r));
    CHECK((r == hipSuccess || r == hipErrorStreamCaptureUnsupported ||
           r == hipErrorStreamCaptureImplicit));
    // hipFree is also blocked during Global capture; defer cleanup to after EndCapture.
    // If hipFreeAsync succeeded, the graph owns the deferred free.
    if (r == hipSuccess) pre = nullptr;
  }

  hipGraph_t graph = nullptr;
  HIP_CHECK(hipStreamEndCapture(capture_stream, &graph));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipStreamDestroy(capture_stream));
  if (pre != nullptr) HIP_CHECK(hipFree(pre));
}

/**
 * End doxygen group StreamOTest.
 * @}
 */
