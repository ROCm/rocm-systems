/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once
#pragma clang diagnostic ignored "-Wsign-compare"
#include "hip_test_context.hh"

#include <catch2/catch_all.hpp>
#include <atomic>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <string>
#include <mutex>
#include <cstdlib>
#include <thread>
#include "hip_test_features.hh"
#include "hip_test_params.hh"

#ifdef ENABLE_YAML_TAGS
#include "hip_test_config.hh"

#define SECOND_ARG(a, b, ...) b
#define GET_TAGS(...) SECOND_ARG(__VA_ARGS__)
#define HIP_TEST_CASE(name) TEST_CASE(#name, GET_TAGS(name))
#define HIP_TEMPLATE_TEST_CASE(name, ...) TEMPLATE_TEST_CASE(#name, GET_TAGS(name), __VA_ARGS__)

#else
#define GET_TAGS(...)
#define HIP_TEST_CASE(name) TEST_CASE(#name, "")
#define HIP_TEMPLATE_TEST_CASE(name, ...) TEMPLATE_TEST_CASE(#name, "", __VA_ARGS__)
#endif

/**
 * @brief Check if running at quick level (level_0).
 * Use this to reduce test parameters for faster execution.
 */
inline bool isQuickLevel() {
  return TestParameterStore::instance().currentTestLevel == "level_0";
}

#if HT_LINUX
#include <sys/resource.h>
#endif

#if !defined(__HIP_ATOMIC_BACKWARD_COMPAT)
#define __HIP_ATOMIC_BACKWARD_COMPAT 1
#endif

#if HT_AMD
#if defined(__has_extension) && __has_extension(clang_atomic_attributes) && __HIP_ATOMIC_BACKWARD_COMPAT
#define HIP_TEST_ATOMIC_BACKWARD_COMPAT_MEMORY [[clang::atomic(fine_grained_memory, remote_memory)]]
#else
#define HIP_TEST_ATOMIC_BACKWARD_COMPAT_MEMORY
#endif
#elif HT_NVIDIA
#define HIP_TEST_ATOMIC_BACKWARD_COMPAT_MEMORY
#endif

#ifdef TEST_CLOCK_CYCLE
#define clock_function() clock64()
#else
#define clock_function() wall_clock64()
#endif

#define HIP_PRINT_STATUS(status) INFO(hipGetErrorName(status) << " at line: " << __LINE__);

#define CHAR_BUF_SIZE 512

#define CONSOLE_PRINT(fmt, ...)                                                                    \
  do {                                                                                             \
    std::printf(fmt "\n", ##__VA_ARGS__);                                                          \
  } while (0)

// DEBUG_PRINT: If ENABLE_DEBUG is defined, prints immediately to console.
// Otherwise, uses Catch2 INFO() - debug messages will only appear if the test fails.
#if defined(ENABLE_DEBUG)
#define DEBUG_PRINT(fmt, ...) CONSOLE_PRINT("[DEBUG]: " fmt, ##__VA_ARGS__)
#else
#define DEBUG_PRINT(fmt, ...)                                                                      \
  do {                                                                                             \
    char buf[CHAR_BUF_SIZE];                                                                       \
    std::snprintf(buf, CHAR_BUF_SIZE, "[INFO]: " fmt, ##__VA_ARGS__);                              \
    INFO(buf);                                                                                     \
  } while (0)
#endif

namespace HipTest {
// Set during static init, which runs on the main thread.
inline const std::thread::id mainThreadId = std::this_thread::get_id();

// Catch2 assertions aren't thread-safe and need a running test case, so passing checks are only
// counted when both hold.
inline bool canCountAssertion() {
  return std::this_thread::get_id() == mainThreadId &&
      Catch::getCurrentContext().getResultCapture() != nullptr;
}
}  // namespace HipTest

// Not thread-safe on failure
// REQUIRE runs on success too so Catch2 counts the check; the message is only built on failure.
#define HIP_CHECK(error)                                                                           \
  {                                                                                                \
    hipError_t localError = error;                                                                 \
    bool hipCheckOk =                                                                              \
        (localError == hipSuccess) || (localError == hipErrorPeerAccessAlreadyEnabled);            \
    if (!hipCheckOk) {                                                                             \
      UNSCOPED_INFO("Error: " << hipGetErrorString(localError) << "\n    Code: " << localError     \
                              << "\n    Str: " << #error << "\n    In File: " << __FILE__          \
                              << "\n    At line: " << __LINE__);                                   \
    }                                                                                              \
    if (!hipCheckOk || HipTest::canCountAssertion()) {                                             \
      REQUIRE(hipCheckOk);                                                                         \
    }                                                                                              \
  }

#define HIP_CHECK_IGNORED_RETURN(error, ignoredError)                                              \
  {                                                                                                \
    hipError_t localError = error;                                                                 \
    if ((localError == ignoredError)) {                                                            \
      INFO("Skipped: " << hipGetErrorString(localError) << "\n    Code: " << localError            \
                     << "\n    Str: " << #error << "\n    In File: " << __FILE__                   \
                     << "\n    At line: " << __LINE__);                                            \
      return;                                                                                      \
    }                                                                                              \
    bool hipCheckOk =                                                                              \
        (localError == hipSuccess) || (localError == hipErrorPeerAccessAlreadyEnabled);            \
    if (!hipCheckOk) {                                                                             \
      UNSCOPED_INFO("Error: " << hipGetErrorString(localError) << "\n    Code: " << localError     \
                              << "\n    Str: " << #error << "\n    In File: " << __FILE__          \
                              << "\n    At line: " << __LINE__);                                   \
    }                                                                                              \
    if (!hipCheckOk || HipTest::canCountAssertion()) {                                             \
      REQUIRE(hipCheckOk);                                                                         \
    }                                                                                              \
  }

// Threaded HIP_CHECKs
#define HIP_CHECK_THREAD(error)                                                                    \
  {                                                                                                \
    /*To see if error has occured in previous threads, stop execution */                           \
    if (TestContext::get().hasErrorOccured() == true) {                                            \
      return; /*This will only work with std::thread and not with std::async*/                     \
    }                                                                                              \
    auto localError = error;                                                                       \
    HCResult result(__LINE__, __FILE__, localError, #error);                                       \
    TestContext::get().addResults(result);                                                         \
  }

#define REQUIRE_THREAD(condition)                                                                  \
  {                                                                                                \
    /*To see if error has occured in previous threads, stop execution */                           \
    if (TestContext::get().hasErrorOccured() == true) {                                            \
      return; /*This will only work with std::thread and not with std::async*/                     \
    }                                                                                              \
    auto localResult = (condition);                                                                \
    HCResult result(__LINE__, __FILE__, hipSuccess, #condition, localResult);                      \
    TestContext::get().addResults(result);                                                         \
  }

// Do not call before all threads have joined
#define HIP_CHECK_THREAD_FINALIZE()                                                                \
  { TestContext::get().finalizeResults(); }

// Per-thread buffer used by INFO_THREAD
inline std::string& threadInfoMessageBuffer() {
  static thread_local std::string buffer;
  return buffer;
}

// Thread-safe counterpart of INFO: stashes a diagnostic message that the next
// CHECK_THREAD attaches to its recorded result.
#define INFO_THREAD(message)                                                                       \
  {                                                                                                \
    std::stringstream threadInfoStream;                                                            \
    threadInfoStream << message;                                                                   \
    threadInfoMessageBuffer() = threadInfoStream.str();                                            \
  }

// Thread-safe counterpart of CHECK
#define CHECK_THREAD(condition)                                                                    \
  {                                                                                                \
    auto localResult = (condition);                                                                \
    std::string threadCall =                                                                       \
        threadInfoMessageBuffer().empty() ? std::string(#condition) : threadInfoMessageBuffer();   \
    HCResult result(__LINE__, __FILE__, hipSuccess, threadCall, localResult);                      \
    TestContext::get().addResults(result);                                                         \
    threadInfoMessageBuffer().clear();                                                             \
  }

// Selects between the thread-safe and the regular check based on a runtime flag.
#define HIP_CHECK_OPT_THREAD(threadSafe, error)                                                    \
  {                                                                                                \
    if (threadSafe) {                                                                              \
      HIP_CHECK_THREAD(error);                                                                     \
    } else {                                                                                       \
      HIP_CHECK(error);                                                                            \
    }                                                                                              \
  }

// Selects between the thread-safe and the regular check based on a runtime flag.
#define REQUIRE_OPT_THREAD(threadSafe, condition)                                                  \
  {                                                                                                \
    if (threadSafe) {                                                                              \
      REQUIRE_THREAD(condition);                                                                   \
    } else {                                                                                       \
      REQUIRE(condition);                                                                          \
    }                                                                                              \
  }


// Check that an expression, errorExpr, evaluates to the expected error_t, expectedError.
#define HIP_CHECK_ERROR(errorExpr, expectedError)                                                  \
  {                                                                                                \
    hipError_t localError = errorExpr;                                                             \
    INFO("Matching Errors: "                                                                       \
         << "\n    Expected Error: " << hipGetErrorString(expectedError)                           \
         << "\n    Expected Code: " << expectedError << '\n'                                       \
         << "                  Actual Error:   " << hipGetErrorString(localError)                  \
         << "\n    Actual Code:   " << localError << "\nStr: " << #errorExpr                       \
         << "\n    In File: " << __FILE__ << "\n    At line: " << __LINE__);                       \
    REQUIRE(localError == expectedError);                                                          \
  }

// Check that an expression, errorExpr, evaluates to the expected error_t, expectedError or
// expectedError1.
#define HIP_CHECK_ERRORS(errorExpr, expectedError, expectedError1)                                 \
  {                                                                                                \
    hipError_t localError = errorExpr;                                                             \
    INFO("Matching Errors: "                                                                       \
         << "\n    Expected Error: " << hipGetErrorString(expectedError)                           \
         << "\n    Expected Code: " << expectedError << " or " << expectedError << '\n'            \
         << "                  Actual Error:   " << hipGetErrorString(localError)                  \
         << "\n    Actual Code:   " << localError << "\nStr: " << #errorExpr                       \
         << "\n    In File: " << __FILE__ << "\n    At line: " << __LINE__);                       \
    REQUIRE((localError == expectedError || localError == expectedError1));                        \
  }

// Not thread-safe
#define HIPRTC_CHECK(error)                                                                        \
  {                                                                                                \
    auto localError = error;                                                                       \
    bool hiprtcCheckOk = (localError == HIPRTC_SUCCESS);                                           \
    if (!hiprtcCheckOk) {                                                                          \
      UNSCOPED_INFO("Error: " << hiprtcGetErrorString(localError) << "\n    Code: " << localError  \
                              << "\n    Str: " << #error << "\n    In File: " << __FILE__          \
                              << "\n    At line: " << __LINE__);                                   \
    }                                                                                              \
    if (!hiprtcCheckOk || HipTest::canCountAssertion()) {                                          \
      REQUIRE(hiprtcCheckOk);                                                                      \
    }                                                                                              \
  }

// Check that an expression, errorExpr, evaluates to the expected error_t, expectedError.
#define HIPRTC_CHECK_ERROR(errorExpr, expectedError)                                               \
  {                                                                                                \
    auto localError = errorExpr;                                                                   \
    INFO("Matching Errors: "                                                                       \
         << "\n    Expected Error: " << hiprtcGetErrorString(expectedError)                        \
         << "\n    Expected Code: " << expectedError << '\n'                                       \
         << "                  Actual Error:   " << hiprtcGetErrorString(localError)               \
         << "\n    Actual Code:   " << localError << "\nStr: " << #errorExpr                       \
         << "\n    In File: " << __FILE__ << "\n    At line: " << __LINE__);                       \
    REQUIRE(localError == expectedError);                                                          \
  }

// Although its assert, it will be evaluated at runtime
#define HIP_ASSERT(x)                                                                              \
  { REQUIRE((x)); }

#define HIPCHECK(error)                                                                            \
  {                                                                                                \
    hipError_t localError = error;                                                                 \
    if ((localError != hipSuccess) && (localError != hipErrorPeerAccessAlreadyEnabled)) {          \
      printf("error: '%s'(%d) from %s at %s:%d\n", hipGetErrorString(localError), localError,      \
             #error, __FILE__, __LINE__);                                                          \
      abort();                                                                                     \
    }                                                                                              \
  }

// Check that an expression, errorExpr, evaluates to the expected error_t, expectedError.
#define HIPRTC_CHECK_ERROR(errorExpr, expectedError)                                               \
  {                                                                                                \
    auto localError = errorExpr;                                                                   \
    INFO("Matching Errors: "                                                                       \
         << "\n    Expected Error: " << hiprtcGetErrorString(expectedError)                        \
         << "\n    Expected Code: " << expectedError << '\n'                                       \
         << "                  Actual Error:   " << hiprtcGetErrorString(localError)               \
         << "\n    Actual Code:   " << localError << "\nStr: " << #errorExpr                       \
         << "\n    In File: " << __FILE__ << "\n    At line: " << __LINE__);                       \
    REQUIRE(localError == expectedError);                                                          \
  }

#define HIPASSERT(condition)                                                                       \
  if (!(condition)) {                                                                              \
    printf("assertion %s at %s:%d \n", #condition, __FILE__, __LINE__);                            \
    abort();                                                                                       \
  }

// Causes the test to stop and be skipped at runtime.
#define HIP_SKIP_TEST(reason)                                                                      \
  {                                                                                                \
    std::cout << "HIP_SKIP_THIS_TEST" << std::endl;                                                \
    SKIP(reason);                                                                                  \
  }

#if HT_NVIDIA
#define CTX_CREATE_DEV(deviceId)                                                                   \
  hipCtx_t context;                                                                                \
  initHipCtx(&context, deviceId);
#define CTX_CREATE() CTX_CREATE_DEV(0)
#define CTX_DESTROY() HIPCHECK(hipCtxDestroy(context));
#define ARRAY_DESTROY(array) HIPCHECK(hipArrayDestroy(array));
#define HIP_TEX_REFERENCE hipTexRef
#define HIP_ARRAY hipArray_t
static void initHipCtx(hipCtx_t* pcontext, int deviceId = 0) {
  HIPCHECK(hipInit(0));
  hipDevice_t device;
  HIPCHECK(hipDeviceGet(&device, deviceId));
  HIPCHECK(hipCtxCreate(pcontext, 0, device));
}

// hipLibrary* / hipModuleLoad use the CUDA driver API on NVIDIA and require
// hipInit() before the first call (hipErrorNotInitialized otherwise). Runtime
// APIs such as hipMalloc or hipStreamCreate initialize implicitly. Tests that
// also call hipModuleLoad or hipKernelGetFunction need CTX_CREATE() instead.
#define HIP_TEST_DRIVER_INIT() HIP_CHECK(hipInit(0))
#else
#define CTX_CREATE()
#define CTX_CREATE_DEV(deviceId)
#define CTX_DESTROY()
#define ARRAY_DESTROY(array) HIPCHECK(hipFreeArray(array));
#define HIP_TEX_REFERENCE textureReference*
#define HIP_ARRAY hipArray_t
#define HIP_TEST_DRIVER_INIT()
#endif

#if defined(__gfx1250__) || defined(__gfx1250_strict__) || defined(__gfx1251__)
// Wrap __cluster_dims__ so a test's host code is NOT compiled away when the
// offload-arch string mixes archs that support clusters with ones that don't
// (e.g. gfx950). The attribute is only emitted for targets with cluster support.
// Note: __gfx1250_strict__ is a separate predefine; __gfx1250__ is NOT defined
// for the gfx1250-strict target, so it must be listed explicitly.
#define CLUSTER_DIMS(...) __cluster_dims__(__VA_ARGS__)
#else
#define CLUSTER_DIMS(...)
#endif

static inline int getWarpSize() {
#if HT_NVIDIA
  return 32;
#elif HT_AMD
  int device = -1;
  int warpSize = -1;
  HIP_CHECK(hipGetDevice(&device));
  HIP_CHECK(hipDeviceGetAttribute(&warpSize, hipDeviceAttributeWarpSize, device));
  return warpSize;
#else
  std::cout<<"Have to be either Nvidia or AMD platform, asserting"<<std::endl;
  assert(false);
#endif
}

static inline bool IsGfx11() {
#if HT_NVIDIA
  return false;
#elif HT_AMD
  int device = -1;
  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDevice(&device));
  HIP_CHECK(hipGetDeviceProperties(&props, device));
  // Get GCN Arch Name and compare to check if it is gfx11
  std::string arch = std::string(props.gcnArchName);
  auto pos = arch.find("gfx11");
  if (pos != std::string::npos)
    return true;
  else
    return false;
#else
  std::cout << "Have to be either Nvidia or AMD platform, asserting" << std::endl;
  assert(false);
#endif
}

static inline bool IsNavi4X() {
#if HT_NVIDIA
  return false;
#elif HT_AMD
  int device = -1;
  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDevice(&device));
  HIP_CHECK(hipGetDeviceProperties(&props, device));
  std::string arch = std::string(props.gcnArchName);
  if (arch.find("gfx1200") != std::string::npos ||
      arch.find("gfx1201") != std::string::npos) {
    // gfx1200 = Navi44, gfx1201 = Navi48
    return true;
  } else {
    return false;
  }
#else
  std::cout << "Have to be either Nvidia or AMD platform, asserting" << std::endl;
  assert(false);
#endif
}

static inline bool IsStrixHalo() {
#if HT_NVIDIA
  return false;
#elif HT_AMD
  int device = -1;
  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDevice(&device));
  HIP_CHECK(hipGetDeviceProperties(&props, device));
  // Get GCN Arch Name and compare to check if it is gfx1151
  std::string arch = std::string(props.gcnArchName);
  if (arch.find("gfx1151") != std::string::npos) {
    return true;
  } else {
    return false;
  }
#else
  std::cout << "Have to be either Nvidia or AMD platform, asserting" << std::endl;
  assert(false);
#endif
}

static inline bool IsGfx90a() {
#if HT_NVIDIA
  return false;
#elif HT_AMD
  int device = -1;
  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDevice(&device));
  HIP_CHECK(hipGetDeviceProperties(&props, device));
  std::string arch = std::string(props.gcnArchName);
  return arch.find("gfx90a") != std::string::npos;
#else
  std::cout << "Have to be either Nvidia or AMD platform, asserting" << std::endl;
  assert(false);
#endif
}

// Utility Functions
namespace HipTest {
static inline int getDeviceCount() {
  int dev = 0;
  HIP_CHECK(hipGetDeviceCount(&dev));
  return dev;
}

// Returns the current system time in microseconds
static inline long long get_time() {
  return std::chrono::high_resolution_clock::now().time_since_epoch() /
      std::chrono::microseconds(1);
}

static inline double elapsed_time(long long startTimeUs, long long stopTimeUs) {
  return ((double)(stopTimeUs - startTimeUs)) / ((double)(1000));
}

static inline unsigned setNumBlocks(unsigned blocksPerCU, unsigned threadsPerBlock, size_t N) {
  int device{0};
  HIP_CHECK(hipGetDevice(&device));
  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDeviceProperties(&props, device));

  unsigned blocks = props.multiProcessorCount * blocksPerCU;
  if (blocks * threadsPerBlock < N) {
    blocks = (N + threadsPerBlock - 1) / threadsPerBlock;
  }

  return blocks;
}

// Threaded version of setNumBlocks - to be used in multi threaded test
// Why? because catch2 does not support multithreaded macro calls
// Make sure you call HIP_CHECK_THREAD_FINALIZE after your threads join
// Also you can not return in threaded functions, due to how HIP_CHECK_THREAD works
static inline void setNumBlocksThread(unsigned blocksPerCU, unsigned threadsPerBlock, size_t N,
                                      unsigned& blocks) {
  int device{0};
  blocks = 0;  // incase error has occured in some other thread and the next call might not execute,
               // we set the blocks size to 0
  HIP_CHECK_THREAD(hipGetDevice(&device));
  hipDeviceProp_t props{};
  HIP_CHECK_THREAD(hipGetDeviceProperties(&props, device));

  blocks = props.multiProcessorCount * blocksPerCU;
  if (blocks * threadsPerBlock > N) {
    blocks = (N + threadsPerBlock - 1) / threadsPerBlock;
  }
}

static inline int RAND_R(unsigned* rand_seed) {
#if defined(_WIN32) || defined(_WIN64)
  srand(*rand_seed);
  return rand();
#else
  return rand_r(rand_seed);
#endif
}

inline bool isImageSupported() {
  int imageSupport = 1;
#if HT_AMD
  int device;
  HIP_CHECK(hipGetDevice(&device));
  HIPCHECK(hipDeviceGetAttribute(&imageSupport, hipDeviceAttributeImageSupport, device));
#endif
  return imageSupport != 0;
}

inline bool isManagedMemorySupportedOnDevice(int device) {
  int managed = 0;
  HIP_CHECK(hipDeviceGetAttribute(&managed, hipDeviceAttributeManagedMemory, device));
  return managed != 0;
}

inline bool isStreamWaitValueSupportedOnDevice(int device) {
  int waitValue = 0;
  HIP_CHECK(hipDeviceGetAttribute(&waitValue, hipDeviceAttributeCanUseStreamWaitValue, device));
  return waitValue != 0;
}

inline bool isPcieAtomicSupported() {
  int pcieAtomic = 1;
  int device;
  HIP_CHECK(hipGetDevice(&device));
  HIP_CHECK(hipDeviceGetAttribute(&pcieAtomic, hipDeviceAttributeHostNativeAtomicSupported, device));
  return pcieAtomic;
}

inline bool isP2PSupported(int& d1, int& d2) {
  int num_devices = HipTest::getDeviceCount();
  int supported  = 1;
  for (auto i = 0u; i < num_devices; ++i) {
    int canAccess = 0;
    for (auto j = 0u; j < num_devices; ++j) {
      if (i != j) {
        HIP_CHECK(hipDeviceCanAccessPeer(&canAccess, i, j));
        if (!canAccess) {
          supported = 0;
          d1 = i;
          d2 = j;
          break;
        }
      }
    }
  }
  return supported;
}

inline bool checkConcurrentKernels(int num_devices) {
  for (auto i = 0; i < num_devices; ++i) {
    HIP_CHECK(hipSetDevice(i));
    int concurrent_kernels = 0;
    HIP_CHECK(hipDeviceGetAttribute(&concurrent_kernels, hipDeviceAttributeConcurrentKernels, i));
    if (!concurrent_kernels) {
      return false;
    }
  }
  if (num_devices > 1) {
    HIP_CHECK(hipSetDevice(0));
  }
  return true;
}

// The runtime reports pageable memory access iff XNACK is on; stall-only XNACK GPUs never
// report xnack+ in gcnArchName.
inline bool isXnackOn() {
#if HT_AMD
  int device = 0;
  int pageable = 0;
  HIP_CHECK(hipGetDevice(&device));
  HIP_CHECK(hipDeviceGetAttribute(&pageable, hipDeviceAttributePageableMemoryAccess, device));
  return pageable != 0;
#else
  return false;
#endif
}

inline bool areWarpMatchFunctionsSupported() {
  int matchFunctionsSupported = 1;
#if HT_NVIDIA
  int device;
  hipDeviceProp_t prop;
  HIP_CHECK(hipGetDevice(&device));
  HIP_CHECK(hipGetDeviceProperties(&prop, device));
  if (prop.major < 7) {
    matchFunctionsSupported = 0;
  }
#endif
  return matchFunctionsSupported != 0;
}

inline bool isKernelArgPrefetchSupported() {
#if HT_AMD && HT_LINUX
  int deviceId = 0;
  HIP_CHECK(hipGetDevice(&deviceId));
  hipDeviceProp_t props;
  HIP_CHECK(hipGetDeviceProperties(&props, deviceId));
  std::cout << "Device Id = " << deviceId << " props.major = " << props.major
            << " props.minor = " << props.minor << std::endl;
  return (props.major == 12 && props.minor >= 5) ? true : false;
#else
  std::cout << "Only Supported for AMD in Linux" << std::endl;
  return false;
#endif
}

/**
 * Canonical skip reasons for HIP_SKIP_TEST (stable strings for logs / ctest filters).
 * Use these instead of duplicating slightly different wording for the same condition.
 */
namespace SkipReason {
inline constexpr char const kSmCountTooSmall[] =
    "sm count is too small for this test.";
inline constexpr char const kPeerAccessUnavailable[] =
    "peer access is not available between devices.";
inline constexpr char const kFewerThanTwoGpus[] =
    "fewer than two GPUs (numDevices < 2).";
inline constexpr char const kMemoryPoolUnsupported[] =
    "runtime does not support memory pools.";
inline constexpr char const kHostPinnedMemoryUnsupported[] =
    "host pinned memory mapping is not supported.";
inline constexpr char const kManagedMemoryUnsupported[] =
    "GPU does not support managed memory.";
inline constexpr char const kPageableMemoryAccessUnsupported[] =
    "pageable access unsupported; hipMallocManaged may host-allocate (OOM risk).";
inline constexpr char const kNoGpuDevice[] = "no GPU device available.";
inline constexpr char const kCoherentHostAllocFailed[] =
    "coherent host allocation failed (SVM may be unsupported).";
inline constexpr char const kMipmappedArraysUnsupported[] =
    "mipmapped arrays are not supported on this device or configuration.";
inline constexpr char const kCooperativeLaunchUnsupported[] =
    "cooperative launch is not supported.";
inline constexpr char const kPcieAtomicUnsupported[] =
    "PCIe atomics are not supported on this device.";
inline constexpr char const kStreamWaitValueUnsupported[] =
    "hipStreamWaitValue is not supported on this device.";
inline constexpr char const kStreamPriorityRangeUnsupported[] =
    "stream priority range is not supported on this device.";
inline constexpr char const kWarpShuffleUnsupported[] =
    "warp shuffle is not supported on this device.";
inline constexpr char const kWarpVoteUnsupported[] =
    "warp vote is not supported on this device.";
inline constexpr char const kVmmUnsupported[] =
    "virtual memory management (VMM) is not supported.";
inline constexpr char const kFineGrainHwUnsupported[] =
    "fine-grained memory / atomic hardware support is not available on this device.";
inline constexpr char const kTextureImageUnsupported[] =
    "texture/image is not supported on this device.";
inline constexpr char const kTextureSamplingLimitedGfx90a[] =
    "gfx90a reports image support but returns wrong data for LOD, gradient and gather "
    "sampling, normalized-float layered/3D textures and mipmapped texture objects "
    "(ROCm/rocm-systems#17143, #17039).";
inline constexpr char const kApiUnsupportedOnNvidia[] =
    "API is not supported on NVIDIA.";
inline constexpr char const kTextureGatherUnsupportedAmd[] =
    "texture gather arrays are not supported on AMD backend.";
inline constexpr char const kPitch2DSamplerModesSupportedOnNvidia[] =
    "Pitch2D normalized coordinates / linear filtering are supported on NVIDIA.";
inline constexpr char const kPitch2DMismatchedPitchAmdOnly[] =
    "mismatched-but-aligned Pitch2D row pitch rejection (HSA pitch-unsupported) is AMD-specific "
    "and ASIC-dependent; the exact addrlib rowPitch varies per GPU.";
inline constexpr char const kGlewInitFailed[] = "GLEW initialization failed.";
inline constexpr char const kAssertionsDisabled[] =
    "assertions are disabled in this build.";
inline constexpr char const kConcurrentKernelExecutionUnsupported[] =
    "concurrent kernel execution is not supported.";
inline constexpr char const kManagedNoConcurrentAccess[] =
    "test targets devices without concurrent managed access.";
inline constexpr char const kHostNumaUnavailable[] =
    "host NUMA is not available.";
inline constexpr char const kGpuXnackNotEnabled[] =
    "GPU is not XNACK-enabled.";
inline constexpr char const kMemcpyPeerSameSrcDstDevice[] =
    "source and destination device are the same.";
inline constexpr char const kRequiredDeviceCountNotMet[] =
    "required number of devices is not available.";
inline constexpr char const kNotEnoughFreeGpuMemory[] =
    "not enough free GPU memory";
inline constexpr char const kNotEnoughFreeHostMemory[] =
    "not enough free host memory";
inline constexpr char const kRequiresLinux[] = "this test requires Linux.";
inline constexpr char const kSdmaSwapUnsupported[] =
    "SDMA swap is not supported on this device.";
inline constexpr char const kConcurrentManagedAccessUnsupported[] =
    "device does not support concurrent managed access.";
inline constexpr char const kSdmaIndirectUnsupported[] =
    "SDMA indirect copy is not supported on this device.";
inline constexpr char const kSdmaWaitSignalUnsupported[] =
    "SDMA copy wait/signal is not supported on this device.";
inline constexpr char const kSdmaPoll64Unsupported[] =
    "SDMA 64-bit poll is not supported on this device.";
}  // namespace SkipReason

/**
 * @brief Helper template that returns the expected arguments of a kernel.
 *
 * @return constexpr std::tuple<FArgs...> the expected arguments of the kernel.
 */
template <typename... FArgs> std::tuple<FArgs...> getExpectedArgs(void(FArgs...)){};

/**
 * @brief Asserts that the types of the arguments of a function match exactly with the types in the
 * function signature.
 * This is necessary because HIP RTC does not do implicit casting of the kernel
 * parameters.
 * In order to get the kernel function signature, this function should only called when
 * RTC is disabled.
 *
 * @tparam F the kernel function
 * @tparam Args the parameters that will be passed to the kernel.
 */
template <typename F, typename... Args> void validateArguments(F f, Args...) {
  using expectedArgsTuple = decltype(getExpectedArgs(f));
  static_assert(std::is_same<expectedArgsTuple, std::tuple<Args...>>::value,
                "Kernel arguments types must match exactly!");
}

/**
 * @brief Launch a kernel using either HIP or HIP RTC.
 *
 * @tparam Typenames A list of typenames used by the kernel (unused if the kernel is not a
 * template).
 * @tparam K The kernel type. Expects a function or template when RTC is disabled. Expects a
 * function pointer instead when RTC is enabled.
 * @tparam Dim Can be either dim3 or int.
 * @tparam Args A list of kernel arguments to be forwarded.
 * @param kernel The kernel to be launched (defined in kernels.hh)
 * @param numBlocks
 * @param numThreads
 * @param memPerBlock
 * @param stream
 * @param packedArgs A list of kernel arguments to be forwarded.
 */
template <typename... Typenames, typename K, typename Dim, typename... Args>
void launchKernel(K kernel, Dim numBlocks, Dim numThreads, std::uint32_t memPerBlock,
                  hipStream_t stream, Args&&... packedArgs) {
#ifndef RTC_TESTING
  validateArguments(kernel, packedArgs...);
  kernel<<<numBlocks, numThreads, memPerBlock, stream>>>(std::forward<Args>(packedArgs)...);
#else
  launchRTCKernel<Typenames...>(kernel, numBlocks, numThreads, memPerBlock, stream,
                                std::forward<Args>(packedArgs)...);
#endif
  HIP_CHECK(hipGetLastError());
}

//---
struct Pinned {
  static const bool isPinned = true;
  static const char* str() { return "Pinned"; };

  static void* Alloc(size_t sizeBytes) {
    void* p;
    HIPCHECK(hipHostMalloc((void**)&p, sizeBytes));
    return p;
  };
};


//---
struct Unpinned {
  static const bool isPinned = false;
  static const char* str() { return "Unpinned"; };

  static void* Alloc(size_t sizeBytes) {
    void* p = malloc(sizeBytes);
    HIPASSERT(p);
    return p;
  };
};


struct Memcpy {
  static const char* str() { return "Memcpy"; };
};

struct MemcpyAsync {
  static const char* str() { return "MemcpyAsync"; };
};


template <typename C> struct MemTraits;


template <> struct MemTraits<Memcpy> {
  static void Copy(void* dest, const void* src, size_t sizeBytes, hipMemcpyKind kind,
                   hipStream_t stream) {
    (void)stream;
    HIPCHECK(hipMemcpy(dest, src, sizeBytes, kind));
  }
};


template <> struct MemTraits<MemcpyAsync> {
  static void Copy(void* dest, const void* src, size_t sizeBytes, hipMemcpyKind kind,
                   hipStream_t stream) {
    HIPCHECK(hipMemcpyAsync(dest, src, sizeBytes, kind, stream));
  }
};

class BlockingContext {
  std::atomic_bool blocked{true};
  hipStream_t stream;

 public:
  BlockingContext(hipStream_t s) : blocked(true), stream(s) {}

  BlockingContext(const BlockingContext& in) {
    blocked = in.blocked_val();
    stream = in.stream_val();
  }

  BlockingContext(const BlockingContext&& in) {
    blocked = in.blocked_val();
    stream = in.stream_val();
  }

  void reset() { blocked = true; }

  BlockingContext& operator=(const BlockingContext& in) {
    blocked = in.blocked_val();
    stream = in.stream_val();
    return *this;
  }

  void block_stream() {
    blocked = true;
    auto blocking_callback = [](hipStream_t, hipError_t, void* data) {
      auto blocked = reinterpret_cast<std::atomic_bool*>(data);
      while (blocked->load()) {
        // Yield this thread till we are waiting
        std::this_thread::yield();
      }
    };
    HIP_CHECK(hipStreamAddCallback(stream, blocking_callback, (void*)&blocked, 0));
  }

  void unblock_stream() {
    blocked = false;
  }

  bool is_blocked() const { return hipStreamQuery(stream) == hipErrorNotReady; }

  bool blocked_val() const { return blocked.load(); }
  hipStream_t stream_val() const { return stream; }
};

#if HT_AMD
/**
 * Enqueues a device-side wait on a stream: work queued after the gate does not start
 * until the host releases it, and no host thread is parked meanwhile.
 *
 * Prefer this over BlockingContext when the gated window contains a HIP call.
 * BlockingContext parks its hipStreamAddCallback callback on the runtime's async-signal
 * thread. It can deadlock whenever the HIP call waits on the GPU.
 */
class StreamGate {
 public:
  explicit StreamGate(hipStream_t stream) : stream_(stream) {}

  ~StreamGate() {
    release();
    if (signal_ != nullptr) {
      static_cast<void>(hipFree(signal_));
    }
  }

  StreamGate(const StreamGate&) = delete;
  StreamGate& operator=(const StreamGate&) = delete;
  StreamGate(StreamGate&&) = delete;
  StreamGate& operator=(StreamGate&&) = delete;

  hipError_t gate() {
    if (signal_ != nullptr) {
      return hipErrorInvalidValue;
    }
    uint64_t* signal = nullptr;
    hipError_t status = hipExtMallocWithFlags(reinterpret_cast<void**>(&signal),
                                              sizeof(uint64_t), hipMallocSignalMemory);
    if (status != hipSuccess) {
      return status;
    }
    __atomic_store_n(signal, kBlocked, __ATOMIC_RELEASE);

    // Use hipStreamWaitValue64 so that __managed__ symbols stay uninitialized;
    // gating with an ordinary kernel launch would initialize them all first. Some
    // managed memory tests depend on this behavior
    // (e.g. Unit_hipManagedKeyword_hipLaunchKernel_SyncBehavior) 
    status = hipStreamWaitValue64(stream_, signal, kReleased, hipStreamWaitValueEq);

    if (status != hipSuccess) {
      static_cast<void>(hipFree(signal));
      return status;
    }
    
    signal_ = signal;
    return hipSuccess;
  }

  void release() {
    if (signal_ != nullptr) {
      __atomic_store_n(signal_, kReleased, __ATOMIC_RELEASE);
    }
  }

  bool is_blocked() const {
    const hipError_t status = hipStreamQuery(stream_);
    if (status != hipSuccess && status != hipErrorNotReady) {
      WARN("hipStreamQuery failed while checking StreamGate");
    }
    return status == hipErrorNotReady;
  }

 private:
  static constexpr uint64_t kBlocked = 0;
  static constexpr uint64_t kReleased = 1;

  hipStream_t stream_;
  uint64_t* signal_ = nullptr;
};
#endif  // HT_AMD

/** Which backend this process is running on.
 *
 *      GPU_ENABLE_PAL | Windows | Linux
 *      unset or ""    | PAL     | ROCr
 *      "0"            | ROCr    | ROCr
 *      "1"            | PAL     | PAL
 *      "2"            | auto    | auto
 *
 *  "2" hands the choice to the runtime, so it is reported as Unknown and the caller stays
 *  permissive rather than guessing.
 */
enum class Backend { kRocr, kPal, kUnknown };

inline Backend ActiveBackend() {
  const std::string env = TestContext::getEnvVar("GPU_ENABLE_PAL");
  if (env.empty()) {
    return TestContext::get().isWindows() ? Backend::kPal : Backend::kRocr;
  }
  if (env == "0") return Backend::kRocr;
  if (env == "1") return Backend::kPal;
  return Backend::kUnknown;
}

}  // namespace HipTest

// Call at the start of tests that require image/texture support to indicate whether it
// is supported on the current device.
#define CHECK_IMAGE_SUPPORT                                                                        \
  if (!HipTest::isImageSupported()) {                                                              \
    HIP_SKIP_TEST(HipTest::SkipReason::kTextureImageUnsupported);                                  \
  }

// Use instead of CHECK_IMAGE_SUPPORT in tests that sample textures with LOD, gradients,
// gather, normalized-float layered/3D formats or mipmapped texture objects. gfx90a reports
// image support, so CHECK_IMAGE_SUPPORT alone lets these run there and return wrong data.
#define CHECK_TEXTURE_SAMPLING_SUPPORT                                                             \
  CHECK_IMAGE_SUPPORT                                                                              \
  if (IsGfx90a()) {                                                                                \
    HIP_SKIP_TEST(HipTest::SkipReason::kTextureSamplingLimitedGfx90a);                             \
  }

// Call at the start of tests that require managed memory support to indicate
// whether it is supported on the current device.
#define CHECK_MANAGED_MEMORY_SUPPORT                                           \
  int current_device_ = 0;                                                     \
  HIP_CHECK(hipGetDevice(&current_device_));                                   \
  if (!HipTest::isManagedMemorySupportedOnDevice(current_device_)) {           \
    HIP_SKIP_TEST(HipTest::SkipReason::kManagedMemoryUnsupported);             \
  }

// Call to check whether managed memory is supported on the given device. Useful
// when validating support across multiple devices without changing the current
// device.
#define CHECK_MANAGED_MEMORY_SUPPORT_ON_DEVICE(device)                         \
  if (!HipTest::isManagedMemorySupportedOnDevice(device)) {                    \
    HIP_SKIP_TEST(HipTest::SkipReason::kManagedMemoryUnsupported);             \
  }

// Call at the start of tests that require hipStreamWaitValue32 or hipStreamWaitValue64
// support on the current device.
#define CHECK_STREAM_WAIT_VALUE_SUPPORT                                        \
  int wait_value_device_ = 0;                                                  \
  HIP_CHECK(hipGetDevice(&wait_value_device_));                                \
  if (!HipTest::isStreamWaitValueSupportedOnDevice(wait_value_device_)) {      \
    HIP_SKIP_TEST(HipTest::SkipReason::kStreamWaitValueUnsupported);           \
  }

#define CHECK_PCIE_ATOMIC_SUPPORT                                                                 \
  if (!HipTest::isPcieAtomicSupported()) {                                                        \
    HIP_SKIP_TEST(HipTest::SkipReason::kPcieAtomicUnsupported);                                   \
  }

#define CHECK_P2P_SUPPORT                                                                          \
  int d1, d2;                                                                                      \
  if (!HipTest::isP2PSupported(d1,d2)) {                                                           \
    std::string msg = "P2P access check failed between dev1:" + std::to_string(d1) + ",dev2:" +    \
                                                                std::to_string(d2);                \
    HIP_SKIP_TEST(msg.c_str());                                                                    \
  }                                                                                                \
// Use this before running tests that rely on warp match functions to check device support and
// skip the current test if they are not available.
#define CHECK_WARP_MATCH_FUNCTIONS_SUPPORT                                                         \
  if (!HipTest::areWarpMatchFunctionsSupported()) {                                                \
    HIP_SKIP_TEST("warp match functions are not supported on this device.");                       \
  }

// Call at the start of tests that require cooperative kernel launch support to indicate
// whether it is supported on the current device.
#define CHECK_COOPERATIVE_LAUNCH_SUPPORT                                                           \
  int current_device_ = 0;                                                                         \
  hipDeviceProp_t device_properties_;                                                              \
  HIP_CHECK(hipGetDevice(&current_device_));                                                       \
  HIP_CHECK(hipGetDeviceProperties(&device_properties_, current_device_));                         \
  if (!device_properties_.cooperativeLaunch) {                                                     \
    HIP_SKIP_TEST(HipTest::SkipReason::kCooperativeLaunchUnsupported);                             \
  }

// Check both cooperative launch capabilities on the current device.
#define CHECK_COOPERATIVE_MULTI_DEVICE_LAUNCH_SUPPORT                                              \
  CHECK_COOPERATIVE_LAUNCH_SUPPORT                                                                \
  if (!device_properties_.cooperativeMultiDeviceLaunch) {                                          \
    HIP_SKIP_TEST(HipTest::SkipReason::kCooperativeLaunchUnsupported);                             \
  }

// Call GENERATE_CAPTURE macro at the start of the test, before using BEGIN/END_CAPTURE.
// Use BEGIN/END_CAPTURE macros to execute APIs in both stream capturing and non-capturing modes.
// Place BEGIN_CAPTURE before the API call and END_CAPTURE after the call.
#define GENERATE_CAPTURE() bool capture = GENERATE(true, false);

#define BEGIN_CAPTURE(stream)                                                                      \
  if (capture && stream != nullptr) {                                                              \
    hipStreamCaptureMode flags = GENERATE(                                                         \
        hipStreamCaptureModeGlobal, hipStreamCaptureModeThreadLocal, hipStreamCaptureModeRelaxed); \
    HIP_CHECK(hipStreamBeginCapture(stream, flags));                                               \
  }

#define END_CAPTURE(stream)                                                                        \
  if (capture && stream != nullptr) {                                                              \
    hipGraph_t graph = nullptr;                                                                    \
    hipGraphExec_t graph_exec = nullptr;                                                           \
    HIP_CHECK(hipStreamEndCapture(stream, &graph));                                                \
    HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));                       \
    HIP_CHECK(hipGraphLaunch(graph_exec, stream));                                                 \
    HIP_CHECK(hipGraphExecDestroy(graph_exec));                                                    \
    HIP_CHECK(hipGraphDestroy(graph));                                                             \
  }

// These macros are used for testing behaviour when sync APIs are being captured. Before
// calling BEGIN_CAPTURE_SYNC, hipError_t variable (capture_err) should be initialized to hipSuccess
// and passed to this macro. The scenario with using this macro should look like this:
// 1. BEGIN_CAPTURE_SYNC(capture_err)
// 2. HIP_CHECK_ERROR(SyncAPI, capture_err)
// 3. END_CAPTURE_SYNC(capture_err)
// Some sync APIs are allowed in relaxed capture mode which is indicated with
// rlx_mode_allowed variable. For other two modes, those APIs return
// hipErrorStreamCaptureUnsupported. These macros shouldn't be used with hipStreamSync and
// hipDeviceSync during capture.
#define BEGIN_CAPTURE_SYNC(capture_err, rlx_mode_allowed)                                          \
  hipStream_t stream;                                                                              \
  GENERATE_CAPTURE();                                                                              \
  if (capture) {                                                                                   \
    HIP_CHECK(hipStreamCreate(&stream));                                                           \
    hipStreamCaptureMode mode = GENERATE(                                                          \
        hipStreamCaptureModeGlobal, hipStreamCaptureModeThreadLocal, hipStreamCaptureModeRelaxed); \
    HIP_CHECK(hipStreamBeginCapture(stream, mode));                                                \
    if (!rlx_mode_allowed) {                                                                       \
      capture_err = hipErrorStreamCaptureImplicit;                                                 \
    } else if (mode != hipStreamCaptureModeRelaxed) {                                              \
      capture_err = hipErrorStreamCaptureUnsupported;                                              \
    }                                                                                              \
  }

// If test has other HIP API calls that depend on sync call that is captured and fails, the rest of
// the test (except freeing the memory) should be skipped after calling END_CAPTURE_SYNC() by
// testing if previously created hipError_t variable (capture_err) doesn't equal hipSuccess.
#define END_CAPTURE_SYNC(capture_err)                                                              \
  if (capture) {                                                                                   \
    hipGraph_t graph;                                                                              \
    hipError_t stream_err = hipSuccess;                                                            \
    if (capture_err != hipSuccess) {                                                               \
      stream_err = hipErrorStreamCaptureInvalidated;                                               \
    }                                                                                              \
    HIP_CHECK_ERROR(hipStreamEndCapture(stream, &graph), stream_err);                              \
    if (graph != nullptr) {                                                                        \
      HIP_CHECK(hipGraphDestroy(graph));                                                           \
    }                                                                                              \
    HIP_CHECK(hipStreamDestroy(stream));                                                           \
  }

// Manage core dumps in specific tests which require it disabled (e.g., hipGetLastErrorOnAbort.cc)
#if HT_LINUX
#define DISABLE_CORE_DUMPS()                                                                       \
  struct rlimit core_limit;                                                                        \
  bool rlimit_saved = false;                                                                       \
  if (getrlimit(RLIMIT_CORE, &core_limit) == 0) {                                                  \
    if (core_limit.rlim_cur != 0) {                                                                \
      struct rlimit new_limit;                                                                     \
      new_limit.rlim_cur = 0;                                                                      \
      new_limit.rlim_max = core_limit.rlim_max;                                                    \
      if (setrlimit(RLIMIT_CORE, &new_limit) == 0) {                                               \
        rlimit_saved = true;                                                                       \
      }                                                                                            \
    }                                                                                              \
  }

#define RESTORE_CORE_DUMPS()                                                                       \
  if (rlimit_saved) {                                                                              \
    setrlimit(RLIMIT_CORE, &core_limit);                                                           \
    rlimit_saved = false;                                                                          \
  }
#else
#define DISABLE_CORE_DUMPS()
#define RESTORE_CORE_DUMPS()
#endif
