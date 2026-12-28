/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <atomic>
#include <chrono>
#include <iterator>
#include <vector>
#include <mutex>
#include <condition_variable>
#include <thread>

/**
 * @addtogroup hipGetDeviceFlags hipGetDeviceFlags
 * @{
 * @ingroup DeviceTest
 * `hipGetDeviceFlags(unsigned int* flags)` -
 * Gets the flags set for current device.
 */

/**
 * Test Description
 * ------------------------
 *  - Validates handling of invalid arguments:
 *    -# When output pointer to the flag is `nullptr`
 *      - Expected output: return `hipErrorInvalidValue`
 * Test source
 * ------------------------
 *  - unit/device/hipGetSetDeviceFlags.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipGetSetDeviceFlags_NullptrFlag) {
  HIP_CHECK_ERROR(hipGetDeviceFlags(nullptr), hipErrorInvalidValue);
}

std::array<unsigned int, 16> getValidFlags() {
  constexpr std::array<unsigned int, 4> scheduleFlags{hipDeviceScheduleAuto, hipDeviceScheduleSpin,
                                                      hipDeviceScheduleYield,
                                                      hipDeviceScheduleBlockingSync};
  constexpr std::array<unsigned int, 2> hostMapFlags{0, hipDeviceMapHost};
  constexpr std::array<unsigned int, 2> localMemResizeFlags{0, 0x10};  // FIXME EXSWCPHIPT-110
  constexpr size_t size = scheduleFlags.size() * hostMapFlags.size() * localMemResizeFlags.size();
  std::array<unsigned int, size> validFlags;
  int i = 0;
  for (auto sf : scheduleFlags) {
    for (auto hf : hostMapFlags) {
      for (auto lf : localMemResizeFlags) {
        validFlags[i] = sf | hf | lf;
        i += 1;
      }
    }
  }
  return validFlags;
}

/**
 * Test Description
 * ------------------------
 *  - Check returned flags against Cartesian product of all
 *    possible valid flag combinations.
 * Test source
 * ------------------------
 *  - unit/device/hipGetSetDeviceFlags.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipGetSetDeviceFlags_ValidFlag) {
  auto validFlags = getValidFlags();

  unsigned int flag = 0;
  HIP_CHECK(hipGetDeviceFlags(&flag));
  REQUIRE(std::find(std::begin(validFlags), std::end(validFlags), flag) != std::end(validFlags));
}

/**
 * Test Description
 * ------------------------
 *  - Validate that returned flags are equal to the ones that have
 *    been previously set.
 *  - Perform validation for all connected devices and all flag combinations.
 * Test source
 * ------------------------
 *  - unit/device/hipGetSetDeviceFlags.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipGetSetDeviceFlags_SetThenGet) {
  auto validFlags = getValidFlags();

  auto devNo = GENERATE(range(0, HipTest::getDeviceCount()));
  HIP_CHECK(hipSetDevice(devNo));

  const unsigned int flag = GENERATE_COPY(from_range(std::begin(validFlags), std::end(validFlags)));
  HIP_CHECK(hipSetDeviceFlags(flag));

  unsigned int getFlag;
  HIP_CHECK(hipGetDeviceFlags(&getFlag));
// flags other than hipDeviceSchedule* are ignore on the ROCm backend
#if HT_NVIDIA
  // CUDA backend will sometimes set other flags
  getFlag = getFlag & hipDeviceScheduleMask;
#endif
  REQUIRE((flag & hipDeviceScheduleMask) == getFlag);
}

/**
 * Test Description
 * ------------------------
 *  - Validate that the returned flags from the main thread are
 *    equal to the flags that are set from another thread.
 * Test source
 * ------------------------
 *  - unit/device/hipGetSetDeviceFlags.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipGetSetDeviceFlags_Threaded) {
  auto validFlags = getValidFlags();

  auto devNo = GENERATE(range(0, HipTest::getDeviceCount()));
  HIP_CHECK(hipSetDevice(devNo));

  std::mutex mut;
  std::condition_variable cv;
  bool ready = false;  // required to avoid spurious wakeups

  const unsigned int flag = GENERATE_COPY(from_range(std::begin(validFlags), std::end(validFlags)));
  std::thread test_thread([&mut, &ready, &cv, devNo, flag]() {
    std::unique_lock<std::mutex> lock(mut);
    cv.wait(lock, [&ready] { return ready; });
    unsigned int getFlag;
    HIP_CHECK_THREAD(hipSetDevice(devNo));
    HIP_CHECK_THREAD(hipGetDeviceFlags(&getFlag));
// flags other than hipDeviceSchedule* are ignore on the ROCm backend
#if HT_NVIDIA
    // CUDA backend will set other flags we aren't concerned about
    getFlag = getFlag & hipDeviceScheduleMask;
#endif
    REQUIRE_THREAD((flag & hipDeviceScheduleMask) == getFlag);
  });

  {
    std::lock_guard<std::mutex> lock(mut);
    HIP_CHECK(hipSetDeviceFlags(flag));
    ready = true;
  }

  cv.notify_one();

  test_thread.join();
  HIP_CHECK_THREAD_FINALIZE();
}

/**
 * Test Description
 * ------------------------
 *  - Create context with flags and validate that valid
 *    flags are returned.
 *  - Perform validation for all connected devices and all flag combinations.
 * Test source
 * ------------------------
 *  - unit/device/hipGetSetDeviceFlags.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipGetDeviceFlags_Positive_Context) {
  auto validFlags = getValidFlags();
  const unsigned int flags =
      GENERATE_COPY(from_range(std::begin(validFlags), std::end(validFlags)));

  HIP_CHECK(hipInit(0));

  hipCtx_t ctx;
  HIP_CHECK(hipCtxCreate(&ctx, flags, 0));

  unsigned int actual_flags;
  HIP_CHECK(hipGetDeviceFlags(&actual_flags));

  REQUIRE(actual_flags == flags);

  HIP_CHECK(hipCtxPopCurrent(&ctx));
  HIP_CHECK(hipCtxDestroy(ctx));
}

/**
 * End doxygen group hipGetDeviceFlags.
 * @}
 */

/**
 * @addtogroup hipSetDeviceFlags hipSetDeviceFlags
 * @{
 * @ingroup DeviceTest
 * `hipSetDeviceFlags(unsigned flags)` -
 * The current device behavior is changed according the flags passed.
 * ________________________
 * Test cases from other modules:
 *  - @ref Unit_hipGetSetDeviceFlags_SetThenGet
 *  - @ref Unit_hipGetSetDeviceFlags_Threaded
 */

/**
 * Test Description
 * ------------------------
 *  - Validates handling of invalid arguments:
 *    -# When flag combinations are invalid
 *      - Expected output: return `hipErrorInvalidValue`
 * Test source
 * ------------------------
 *  - unit/device/hipGetSetDeviceFlags.cc
 * Test requirements
 * ------------------------
 *  - Platform specific (NVIDIA)
 *  - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipGetSetDeviceFlags_InvalidFlag) {
  const unsigned int invalidFlag = GENERATE(0xb011,     // schedule flags should not overlap
                                            0xb101,     // schedule flags should not overlap
                                            0xb110,     // schedule flags should not overlap
                                            0xb111,     // schedule flags should not overlap
                                            0xb100000,  // out of bounds
                                            0xFFFF);
  CAPTURE(invalidFlag);
  HIP_CHECK_ERROR(hipSetDeviceFlags(invalidFlag), hipErrorInvalidValue);
}

static __global__ void IncrementValue(int* value) { *value += 1; }

/**
 * Test Description
 * ------------------------
 *  - Change the scheduling flags after a stream has run work, then queue kernels and host
 *    functions on that blocking stream and kernels on the null stream, which have to wait for it.
 *    Everything completes, also after the flags change back and forth (rocm-systems#18141: after
 *    a change to hipDeviceScheduleBlockingSync the completion callbacks were lost and the next
 *    synchronization hung).
 * Test source
 * ------------------------
 *  - unit/device/hipGetSetDeviceFlags.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipSetDeviceFlags_ChangeScheduleAfterStreamUse) {
  unsigned int saved_flags = 0;
  HIP_CHECK(hipGetDeviceFlags(&saved_flags));
  struct RestoreFlags {
    unsigned int flags;
    ~RestoreFlags() { static_cast<void>(hipSetDeviceFlags(flags)); }
  } restore{saved_flags};

  const unsigned int initial = GENERATE(hipDeviceScheduleSpin, hipDeviceScheduleBlockingSync);
  const unsigned int changed =
      initial == hipDeviceScheduleSpin ? hipDeviceScheduleBlockingSync : hipDeviceScheduleSpin;
  HIP_CHECK(hipSetDeviceFlags(initial));

  // No resource guards: if a completion is lost the stream never drains, and a guard's destructor
  // would then hang instead of the test failing.
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));
  int* value = nullptr;
  HIP_CHECK(hipMalloc(&value, sizeof(int)));
  HIP_CHECK(hipMemsetAsync(value, 0, sizeof(int), stream));
  HIP_CHECK(hipMemsetAsync(value, 0, sizeof(int), nullptr));
  HIP_CHECK(hipDeviceSynchronize());

  // Static: a callback that runs late must not touch a finished test's stack
  static std::atomic<int> callbacks;
  callbacks = 0;
  // More iterations than the stream has signals, so signals are reused after each change
  constexpr int kIterations = 100;
  int expected = 0;
  for (const unsigned int flags : {changed, initial, changed}) {
    CAPTURE(initial, flags);
    HIP_CHECK(hipSetDeviceFlags(flags));
    for (int i = 0; i < kIterations; ++i) {
      IncrementValue<<<1, 1, 0, stream>>>(value);
      HIP_CHECK(hipGetLastError());
      HIP_CHECK(hipLaunchHostFunc(
          stream, [](void*) { callbacks.fetch_add(1, std::memory_order_relaxed); }, nullptr));
      // The null stream waits for the blocking stream before this kernel runs
      IncrementValue<<<1, 1, 0, nullptr>>>(value);
      HIP_CHECK(hipGetLastError());
      expected += 2;
    }

    hipEvent_t done = nullptr;
    HIP_CHECK(hipEventCreate(&done));
    HIP_CHECK(hipEventRecord(done, nullptr));
    hipError_t done_status = hipErrorNotReady;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (done_status == hipErrorNotReady && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      done_status = hipEventQuery(done);
    }
    REQUIRE(done_status == hipSuccess);
    HIP_CHECK(hipEventDestroy(done));
    HIP_CHECK(hipStreamSynchronize(stream));
    REQUIRE(callbacks.load() == expected / 2);

    int result = 0;
    HIP_CHECK(hipMemcpy(&result, value, sizeof(int), hipMemcpyDeviceToHost));
    REQUIRE(result == expected);
  }

  HIP_CHECK(hipFree(value));
  HIP_CHECK(hipStreamDestroy(stream));
}
