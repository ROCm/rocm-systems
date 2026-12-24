/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip_test_process.hh>
#include <utils.hh>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

/**
 * @addtogroup hipGraphExecDestroy hipGraphExecDestroy
 * @{
 * @ingroup GraphTest
 * `hipGraphExecDestroy(hipGraphExec_t graphExec)` -
 * Destroys an executable graph
 */

/**
 * Test Description
 * ------------------------
 *    - Test to verify API behavior with invalid arguments:
 *        -# GraphExec is nullptr
 *        -# GraphExec is uninitialized
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExecDestroy.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipGraphExecDestroy_Negative_Parameters) {
  SECTION("Pass hipGraphExecDestroy with nullptr") {
    HIP_CHECK_ERROR(hipGraphExecDestroy(nullptr), hipErrorInvalidValue);
  }

  SECTION("Pass hipGraphExecDestroy with un-initilze structure") {
    hipGraphExec_t graph_exec{};
    HIP_CHECK_ERROR(hipGraphExecDestroy(graph_exec), hipErrorInvalidValue);
  }
}

/**
 * Test Description
 * ------------------------
 *    - Basic positive test for hipGraphExecDestroy
 *    - create an executable graph and then destroy it
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExecDestroy.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_hipGraphExecDestroy_Positive_Basic) {
  hipGraph_t graph;
  hipGraphExec_t graphExec;
  hipStream_t streamForGraph;
  hipGraphNode_t memsetNode;

  HIP_CHECK(hipGraphCreate(&graph, 0));
  HIP_CHECK(hipStreamCreate(&streamForGraph));

  char* devData;
  HIP_CHECK(hipMalloc(&devData, 1024));
  hipMemsetParams memsetParams{};
  memset(&memsetParams, 0, sizeof(memsetParams));
  memsetParams.dst = reinterpret_cast<void*>(devData);
  memsetParams.value = 0;
  memsetParams.pitch = 0;
  memsetParams.elementSize = sizeof(char);
  memsetParams.width = 1024;
  memsetParams.height = 1;
  HIP_CHECK(hipGraphAddMemsetNode(&memsetNode, graph, nullptr, 0, &memsetParams));

  HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  REQUIRE(graphExec != nullptr);
  HIP_CHECK(hipGraphLaunch(graphExec, streamForGraph));
  HIP_CHECK(hipStreamSynchronize(streamForGraph));

  HIP_CHECK(hipFree(devData));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipGraphExecDestroy(graphExec));
  HIP_CHECK(hipStreamDestroy(streamForGraph));
}

namespace {

// Waits until the host sets *release, then clears it, so each launch of the graph takes one
// release. Returns after timeout_ticks, so a deadlock fails the test instead of hanging the GPU.
__global__ void InFlightDestroyWait(volatile int* release, long long timeout_ticks) {
#if HT_AMD
  const long long start = wall_clock64();
  while (*release == 0) {
    if (wall_clock64() - start > timeout_ticks) return;
  }
#else
  const long long start = clock64();
  while (*release == 0) {
    if (clock64() - start > timeout_ticks) return;
  }
#endif
  *release = 0;
}

// Stores value to out. Runs after InFlightDestroyWait in the graph, so it shows the graph ran to
// the end.
__global__ void InFlightDestroyStore(int* out, int value) { *out = value; }

// The null-stream hipMemcpy issued right after hipGraphExecDestroy, while the launch is in flight.
enum class CopyAfterDestroy {
  kNone,
  kSmallDeviceToHost,     // 4 bytes
  kPageableHostToDevice,  // kLargeCopyBytes from malloc'd memory: staged SDMA copies
  kPageableDeviceToHost,  // kLargeCopyBytes to malloc'd memory: staged SDMA copies
};

// What the row checks after hipGraphExecDestroy. kResetInFlight and kOtherDevice run while the
// launch is in flight; the others after it completes and the stream is synchronized.
enum class AfterComplete {
  kNothing,
  // The exec's user object is released within kReclaimDeadline, with no further graph calls.
  kReclaimed,
  // A kernel on the null stream waits for the host. hipGraphLaunch of another graph on a
  // non-blocking stream must return before the host releases it.
  kLaunchBehindGatedNullStream,
  // hipDeviceReset, then a graph instantiate, launch and synchronize work.
  kDeviceReset,
  // hipDeviceReset while the launch is in flight, and a null-stream kernel that waits for the
  // host holds back destroying the exec after the launch completes. hipDeviceReset returns only
  // after the exec is destroyed (its user object is released), then a new graph launch works.
  kResetInFlight,
  // A null-stream kernel waits for the host, so destroying the exec waits for it on device 0.
  // hipDeviceGraphMemTrim and hipDeviceReset on device 1 must return meanwhile. Needs 2 devices.
  kOtherDevice,
};

// Larger than the staging buffer, so the copy waits for its own earlier SDMA chunks while the
// launch is in flight. On gfx90x (not gfx90a) ROCr defers SDMA copies with pending
// dependencies to its async events thread, which is where the exec is destroyed.
constexpr size_t kLargeCopyBytes = 64 << 20;

struct InFlightDestroyCase {
  const char* description;
  bool mem_alloc;            // the graph allocates its buffer with a MemAlloc node
  bool mem_free;             // ... and frees it with a MemFree node; otherwise hipFreeAsync after
  bool in_child_graph;       // the nodes are in a child graph of the launched graph
  int launches;              // launches queued before hipGraphExecDestroy
  bool sync_first;           // release and synchronize before hipGraphExecDestroy
  bool graph_destroy_first;  // hipGraphDestroy before hipGraphExecDestroy
  bool trim_after;           // hipDeviceGraphMemTrim right after hipGraphExecDestroy
  CopyAfterDestroy copy;     // null-stream hipMemcpy right after hipGraphExecDestroy
  AfterComplete then;        // checked after the launch completes
  // Expected outcome: the child finishes before the deadline, hipGraphExecDestroy returns
  // expected_destroy, and the output holds expected_value.
  hipError_t expected_destroy;
  int expected_value;
};

constexpr int kStoredValue = 42;
constexpr auto kNone = CopyAfterDestroy::kNone;
constexpr auto kSmallD2H = CopyAfterDestroy::kSmallDeviceToHost;
constexpr auto kPageableH2D = CopyAfterDestroy::kPageableHostToDevice;
constexpr auto kPageableD2H = CopyAfterDestroy::kPageableDeviceToHost;
constexpr auto kNothing = AfterComplete::kNothing;
constexpr auto kReclaimed = AfterComplete::kReclaimed;
constexpr auto kGatedLaunch = AfterComplete::kLaunchBehindGatedNullStream;
constexpr auto kDeviceReset = AfterComplete::kDeviceReset;
constexpr auto kResetInFlight = AfterComplete::kResetInFlight;
constexpr auto kOtherDevice = AfterComplete::kOtherDevice;

// Columns: description, mem_alloc, mem_free, in_child_graph, launches, sync_first,
// graph_destroy_first, trim_after, copy, then, expected_destroy, expected_value.
const InFlightDestroyCase kInFlightDestroyCases[] = {
    {"positive: MemAlloc and MemFree nodes, destroyed while the launch is in flight", true, true,
     false, 1, false, false, false, kNone, kNothing, hipSuccess, kStoredValue},
    {"baseline: MemAlloc and MemFree nodes, synchronized before destroy", true, true, false, 1,
     true, false, false, kNone, kNothing, hipSuccess, kStoredValue},
    {"positive: no MemAlloc node, destroyed while the launch is in flight", false, false, false, 1,
     false, false, false, kNone, kNothing, hipSuccess, kStoredValue},
    {"corner: MemAlloc node without MemFree, freed with hipFreeAsync after destroy", true, false,
     false, 1, false, false, false, kNone, kNothing, hipSuccess, kStoredValue},
    {"corner: hipGraphDestroy before hipGraphExecDestroy, both while in flight", true, true, false,
     1, false, true, false, kNone, kNothing, hipSuccess, kStoredValue},
    {"corner: hipDeviceGraphMemTrim right after destroying an in-flight exec", true, true, false, 1,
     false, false, true, kNone, kNothing, hipSuccess, kStoredValue},
    {"corner: 4-byte null-stream hipMemcpy right after destroying an in-flight exec", true, true,
     false, 1, false, false, false, kSmallD2H, kNothing, hipSuccess, kStoredValue},
    {"regression: 64 MiB pageable H2D hipMemcpy right after destroying an in-flight exec", true,
     true, false, 1, false, false, false, kPageableH2D, kNothing, hipSuccess, kStoredValue},
    {"regression: 64 MiB pageable D2H hipMemcpy right after destroying an in-flight exec", true,
     true, false, 1, false, false, false, kPageableD2H, kNothing, hipSuccess, kStoredValue},
    {"regression: MemAlloc and MemFree in a child graph, 64 MiB pageable H2D after destroy", true,
     true, true, 1, false, false, false, kPageableH2D, kNothing, hipSuccess, kStoredValue},
    {"corner: synchronized before destroy, then 64 MiB pageable H2D hipMemcpy", true, true, false,
     1, true, false, false, kPageableH2D, kNothing, hipSuccess, kStoredValue},
    {"control: no MemAlloc node, 64 MiB pageable H2D hipMemcpy right after destroy", false, false,
     false, 1, false, false, false, kPageableH2D, kNothing, hipSuccess, kStoredValue},
    {"boundary: 8 launches, destroyed while the last is in flight", true, true, false, 8, false,
     false, false, kNone, kNothing, hipSuccess, kStoredValue},
    {"boundary: 8 launches, destroyed in flight, then 64 MiB pageable H2D hipMemcpy", true, true,
     false, 8, false, false, false, kPageableH2D, kNothing, hipSuccess, kStoredValue},
    {"positive: destroyed in flight, exec reclaimed after completion without another graph call",
     true, true, false, 1, false, true, false, kNone, kReclaimed, hipSuccess, kStoredValue},
    {"positive: destroyed in flight, then hipGraphLaunch behind a host-gated null-stream kernel",
     true, true, false, 1, false, false, false, kNone, kGatedLaunch, hipSuccess, kStoredValue},
    {"corner: destroyed in flight, then hipDeviceReset and a new graph launch", true, true, false,
     1, false, false, false, kNone, kDeviceReset, hipSuccess, kStoredValue},
    {"corner: hipDeviceReset while the destroyed exec's launch is in flight", true, true, false, 1,
     false, true, false, kNone, kResetInFlight, hipSuccess, kStoredValue},
    {"positive: trim and reset on device 1 while destroying an exec waits on device 0", true, true,
     false, 1, false, true, false, kNone, kOtherDevice, hipSuccess, kStoredValue},
};

// A deadlocked child is killed after this long. A row takes well under a second.
constexpr int kInFlightDestroyDeadlineSeconds = 30;
// The last launch is released this long after hipGraphExecDestroy returns, so the copy after
// the destroy is issued while the launch is in flight.
constexpr auto kInFlightDestroyReleaseDelay = std::chrono::milliseconds(100);
// How long a released exec may take to be reclaimed.
constexpr auto kReclaimDeadline = std::chrono::seconds(5);
constexpr const char* kInFlightDestroyRowEnv = "HIP_TEST_GRAPH_EXEC_DESTROY_IN_FLIGHT_ROW";

// Runs the child to completion and returns its exit code, or kills it after the deadline and sets
// timed_out. Same as RunChildWithDeadline in unit/memory/memcpyBatchAsync_common.hh.
int RunInFlightDestroyChild(hip::SpawnProc& child, const std::string& args, int deadline_seconds,
                            bool& timed_out) {
  timed_out = false;
  if (child.spawn(args) != 0) {
    return -1;
  }
  std::mutex mutex;
  std::condition_variable condition;
  bool finished = false;
  std::thread watchdog([&] {
    std::unique_lock<std::mutex> lock(mutex);
    if (!condition.wait_for(lock, std::chrono::seconds(deadline_seconds),
                            [&] { return finished; })) {
      timed_out = true;
#if HT_WIN
      TerminateProcess(child.getProcess().hProcess, 1);
#else
      kill(child.getProcess(), SIGKILL);
#endif
    }
  });
  const int exit_code = child.wait();
  {
    std::lock_guard<std::mutex> lock(mutex);
    finished = true;
  }
  condition.notify_all();
  watchdog.join();
  return exit_code;
}

// User object destructor: records that the exec holding the object was destroyed.
void SetReclaimed(void* reclaimed) {
  static_cast<std::atomic<bool>*>(reclaimed)->store(true);
}

// How long kResetInFlight holds the null stream.
constexpr auto kNullStreamHold = std::chrono::seconds(1);

// Waits up to kReclaimDeadline for reclaimed, without HIP calls.
bool WaitReclaimed(const std::atomic<bool>& reclaimed) {
  const auto deadline = std::chrono::steady_clock::now() + kReclaimDeadline;
  while (!reclaimed.load() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return reclaimed.load();
}

// Instantiates a graph with one kernel that stores kStoredValue to out.
void InstantiateStoreGraph(int* out, hipGraph_t* graph, hipGraphExec_t* exec) {
  int value = kStoredValue;
  void* args[] = {&out, &value};
  hipKernelNodeParams params{};
  params.func = reinterpret_cast<void*>(InFlightDestroyStore);
  params.gridDim = dim3(1);
  params.blockDim = dim3(1);
  params.kernelParams = args;
  HIP_CHECK(hipGraphCreate(graph, 0));
  hipGraphNode_t node = nullptr;
  HIP_CHECK(hipGraphAddKernelNode(&node, *graph, nullptr, 0, &params));
  HIP_CHECK(hipGraphInstantiate(exec, *graph, nullptr, nullptr, 0));
}

// Releases one launch: sets *release and waits until its InFlightDestroyWait clears it.
void ReleaseOneLaunch(int* release) {
  __atomic_store_n(release, 1, __ATOMIC_SEQ_CST);
  while (__atomic_load_n(release, __ATOMIC_SEQ_CST) != 0) {
    std::this_thread::yield();
  }
}

// Adds the alloc -> wait -> store -> copy -> free chain of a row to graph. Sets *target to the
// buffer the graph stores to. The other pointers are the kernel arguments.
void AddInFlightDestroyNodes(const InFlightDestroyCase& c, hipGraph_t graph, int device,
                             int* output, int** release, long long* timeout_ticks, int* value,
                             int** target) {
  hipGraphNode_t last = nullptr;
  *target = output;
  if (c.mem_alloc) {
    hipMemAllocNodeParams alloc_params{};
    alloc_params.poolProps.allocType = hipMemAllocationTypePinned;
    alloc_params.poolProps.location.type = hipMemLocationTypeDevice;
    alloc_params.poolProps.location.id = device;
    alloc_params.bytesize = sizeof(int);
    HIP_CHECK(hipGraphAddMemAllocNode(&last, graph, nullptr, 0, &alloc_params));
    *target = static_cast<int*>(alloc_params.dptr);
  }

  // Keeps the launch in flight until the host releases it.
  void* wait_args[] = {release, timeout_ticks};
  hipKernelNodeParams wait_params{};
  wait_params.func = reinterpret_cast<void*>(InFlightDestroyWait);
  wait_params.gridDim = dim3(1);
  wait_params.blockDim = dim3(1);
  wait_params.kernelParams = wait_args;
  hipGraphNode_t wait_node = nullptr;
  HIP_CHECK(
      hipGraphAddKernelNode(&wait_node, graph, last ? &last : nullptr, last ? 1 : 0, &wait_params));
  last = wait_node;

  void* store_args[] = {target, value};
  hipKernelNodeParams store_params{};
  store_params.func = reinterpret_cast<void*>(InFlightDestroyStore);
  store_params.gridDim = dim3(1);
  store_params.blockDim = dim3(1);
  store_params.kernelParams = store_args;
  hipGraphNode_t store_node = nullptr;
  HIP_CHECK(hipGraphAddKernelNode(&store_node, graph, &last, 1, &store_params));
  last = store_node;

  if (c.mem_alloc) {
    hipGraphNode_t copy_node = nullptr;
    HIP_CHECK(hipGraphAddMemcpyNode1D(&copy_node, graph, &last, 1, output, *target, sizeof(int),
                                      hipMemcpyDeviceToDevice));
    last = copy_node;
    if (c.mem_free) {
      hipGraphNode_t free_node = nullptr;
      HIP_CHECK(hipGraphAddMemFreeNode(&free_node, graph, &last, 1, *target));
    }
  }
}

// Checks that a graph instantiated after hipDeviceReset runs.
void CheckStoreGraphAfterReset() {
  int* out = nullptr;
  HIP_CHECK(hipMalloc(&out, sizeof(int)));
  HIP_CHECK(hipMemset(out, 0, sizeof(int)));
  hipGraph_t store_graph = nullptr;
  hipGraphExec_t store_exec = nullptr;
  InstantiateStoreGraph(out, &store_graph, &store_exec);
  HIP_CHECK(hipGraphLaunch(store_exec, nullptr));
  HIP_CHECK(hipStreamSynchronize(nullptr));
  int result = 0;
  HIP_CHECK(hipMemcpy(&result, out, sizeof(int), hipMemcpyDeviceToHost));
  REQUIRE(result == kStoredValue);
  HIP_CHECK(hipGraphExecDestroy(store_exec));
  HIP_CHECK(hipGraphDestroy(store_graph));
  HIP_CHECK(hipFree(out));
}

void RunInFlightDestroyCase(const InFlightDestroyCase& c) {
  INFO(c.description);
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  int device_count = 0;
  HIP_CHECK(hipGetDeviceCount(&device_count));
  if (c.then == kOtherDevice) {
    // The parent test skips the row with fewer devices.
    REQUIRE(device_count >= 2);
  }

  int* release = nullptr;
  HIP_CHECK(hipHostMalloc(&release, sizeof(int)));
  *release = 0;
  int* output = nullptr;
  HIP_CHECK(hipMalloc(&output, sizeof(int)));
  HIP_CHECK(hipMemset(output, 0, sizeof(int)));
  hipStream_t stream = nullptr;
  // kResetInFlight gates the null stream while the launch is in flight, so the launch must not
  // wait for it.
  HIP_CHECK(hipStreamCreateWithFlags(
      &stream, c.then == kResetInFlight ? hipStreamNonBlocking : hipStreamDefault));
  // Allocated before the launch, so the copy after hipGraphExecDestroy is the only new work.
  std::vector<char> large_host;
  void* large_device = nullptr;
  if (c.copy == kPageableH2D || c.copy == kPageableD2H) {
    large_host.assign(kLargeCopyBytes, 1);
    HIP_CHECK(hipMalloc(&large_device, kLargeCopyBytes));
  }

  // The wait timeout is longer than the child deadline, so it cannot end a deadlock before the
  // watchdog sees it.
  long long timeout_ticks = 2LL * kInFlightDestroyDeadlineSeconds * 1000000 * SpinTicksPerUs();
  int value = kStoredValue;
  int* target = nullptr;
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  if (c.in_child_graph) {
    hipGraph_t child = nullptr;
    HIP_CHECK(hipGraphCreate(&child, 0));
    AddInFlightDestroyNodes(c, child, device, output, &release, &timeout_ticks, &value, &target);
    hipGraphNode_t child_node = nullptr;
    HIP_CHECK(hipGraphAddChildGraphNode(&child_node, graph, nullptr, 0, child));
    HIP_CHECK(hipGraphDestroy(child));
  } else {
    AddInFlightDestroyNodes(c, graph, device, output, &release, &timeout_ticks, &value, &target);
  }

  // Moved to the graph and retained by the exec, so it is released when both are destroyed.
  std::atomic<bool> reclaimed{false};
  if (c.then == kReclaimed || c.then == kResetInFlight || c.then == kOtherDevice) {
    hipUserObject_t object = nullptr;
    HIP_CHECK(hipUserObjectCreate(&object, &reclaimed, SetReclaimed, 1,
                                  hipUserObjectNoDestructorSync));
    HIP_CHECK(hipGraphRetainUserObject(graph, object, 1, hipGraphUserObjectMove));
  }

  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

  // Releases every launch but the last from another thread: a repeat launch of a graph with
  // MemAlloc nodes may wait for the previous launch.
  std::thread releaser([release, launches = c.launches] {
    for (int i = 1; i < launches; ++i) {
      ReleaseOneLaunch(release);
    }
  });
  for (int i = 0; i < c.launches; ++i) {
    HIP_CHECK(hipGraphLaunch(graph_exec, stream));
  }
  releaser.join();
  if (c.sync_first) {
    ReleaseOneLaunch(release);
    HIP_CHECK(hipStreamSynchronize(stream));
  }
  if (c.graph_destroy_first) {
    HIP_CHECK(hipGraphDestroy(graph));
  }
  // The last launch is released only after hipGraphExecDestroy returns: it must not wait for
  // the launch.
  const hipError_t destroy = hipGraphExecDestroy(graph_exec);
  std::thread last_releaser;
  if (!c.sync_first) {
    last_releaser = std::thread([release] {
      std::this_thread::sleep_for(kInFlightDestroyReleaseDelay);
      ReleaseOneLaunch(release);
    });
  }
  if (c.then == kResetInFlight) {
    REQUIRE(destroy == c.expected_destroy);
    // The launch completes after kInFlightDestroyReleaseDelay, but destroying the exec unmaps its
    // memory on the null stream, which waits for the host for kNullStreamHold. hipDeviceReset
    // doesn't destroy the null stream, so it doesn't wait for this kernel itself.
    int* hold = nullptr;
    HIP_CHECK(hipHostMalloc(&hold, sizeof(int)));
    *hold = 0;
    hipLaunchKernelGGL(InFlightDestroyWait, dim3(1), dim3(1), 0, nullptr, hold, timeout_ticks);
    HIP_CHECK(hipGetLastError());
    std::thread hold_releaser([hold] {
      std::this_thread::sleep_for(kNullStreamHold);
      ReleaseOneLaunch(hold);
    });
    // Reset frees every allocation and stream, so nothing below is cleaned up.
    HIP_CHECK(hipDeviceReset());
    const bool reclaimed_at_reset = reclaimed.load();
    hold_releaser.join();
    last_releaser.join();
    REQUIRE(reclaimed_at_reset);
    CheckStoreGraphAfterReset();
    return;
  }
  if (c.then == kOtherDevice) {
    REQUIRE(destroy == c.expected_destroy);
    // Queued behind the launch on the blocking stream, so it waits for the host after the launch
    // completes, and the unmap that destroying the exec issues on the null stream waits for it.
    hipLaunchKernelGGL(InFlightDestroyWait, dim3(1), dim3(1), 0, nullptr, release,
                       timeout_ticks);
    HIP_CHECK(hipGetLastError());
    last_releaser.join();
    // Give the completion callback time to hand the exec to device 0's worker. No HIP call
    // reports the hand-off, so this is best effort: if the callback is later than this, the
    // calls below still check that device 1 doesn't wait for an exec whose launch is in flight
    // on device 0, but not that it doesn't wait for device 0's worker.
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    REQUIRE(!reclaimed.load());
    const int other = (device + 1) % device_count;
    HIP_CHECK(hipDeviceGraphMemTrim(other));
    HIP_CHECK(hipSetDevice(other));
    HIP_CHECK(hipDeviceReset());
    HIP_CHECK(hipSetDevice(device));
    REQUIRE(!reclaimed.load());
    ReleaseOneLaunch(release);
    HIP_CHECK(hipStreamSynchronize(nullptr));
    REQUIRE(WaitReclaimed(reclaimed));
    int result = 0;
    HIP_CHECK(hipMemcpy(&result, output, sizeof(int), hipMemcpyDeviceToHost));
    REQUIRE(result == c.expected_value);
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipFree(output));
    HIP_CHECK(hipHostFree(release));
    return;
  }
  if (c.trim_after) {
    HIP_CHECK(hipDeviceGraphMemTrim(device));
  }
  switch (c.copy) {
    case kNone:
      break;
    case kSmallD2H: {
      int copied = 0;
      HIP_CHECK(hipMemcpy(&copied, output, sizeof(int), hipMemcpyDeviceToHost));
      break;
    }
    case kPageableH2D:
      HIP_CHECK(hipMemcpy(large_device, large_host.data(), kLargeCopyBytes, hipMemcpyHostToDevice));
      break;
    case kPageableD2H:
      HIP_CHECK(hipMemcpy(large_host.data(), large_device, kLargeCopyBytes, hipMemcpyDeviceToHost));
      break;
  }
  if (last_releaser.joinable()) {
    last_releaser.join();
  }
  HIP_CHECK(hipStreamSynchronize(stream));
  if (c.mem_alloc && !c.mem_free) {
    HIP_CHECK(hipFreeAsync(target, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
  }
  int result = 0;
  HIP_CHECK(hipMemcpy(&result, output, sizeof(int), hipMemcpyDeviceToHost));

  REQUIRE(destroy == c.expected_destroy);
  REQUIRE(result == c.expected_value);

  switch (c.then) {
    case kNothing:
      break;
    case kReclaimed:
      // No HIP calls while waiting: the exec must be destroyed without another graph call.
      REQUIRE(WaitReclaimed(reclaimed));
      break;
    case kGatedLaunch: {
      hipStream_t non_blocking = nullptr;
      HIP_CHECK(hipStreamCreateWithFlags(&non_blocking, hipStreamNonBlocking));
      HIP_CHECK(hipMemset(output, 0, sizeof(int)));
      // The store graph runs on a stream that doesn't wait for the null stream.
      HIP_CHECK(hipStreamSynchronize(nullptr));
      hipGraph_t store_graph = nullptr;
      hipGraphExec_t store_exec = nullptr;
      InstantiateStoreGraph(output, &store_graph, &store_exec);
      hipLaunchKernelGGL(InFlightDestroyWait, dim3(1), dim3(1), 0, nullptr, release,
                         timeout_ticks);
      HIP_CHECK(hipGetLastError());
      // The null stream now waits for the host, which releases it only after the launch returns.
      HIP_CHECK(hipGraphLaunch(store_exec, non_blocking));
      HIP_CHECK(hipStreamSynchronize(non_blocking));
      ReleaseOneLaunch(release);
      HIP_CHECK(hipStreamSynchronize(nullptr));
      HIP_CHECK(hipMemcpy(&result, output, sizeof(int), hipMemcpyDeviceToHost));
      REQUIRE(result == kStoredValue);
      HIP_CHECK(hipGraphExecDestroy(store_exec));
      HIP_CHECK(hipGraphDestroy(store_graph));
      HIP_CHECK(hipStreamDestroy(non_blocking));
      break;
    }
    case kDeviceReset: {
      // Reset frees every allocation and stream, so nothing below is cleaned up.
      HIP_CHECK(hipDeviceReset());
      CheckStoreGraphAfterReset();
      return;
    }
    case kResetInFlight:
    case kOtherDevice:
      break;
  }

  if (!c.graph_destroy_first) {
    HIP_CHECK(hipGraphDestroy(graph));
  }
  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipFree(output));
  if (large_device != nullptr) {
    HIP_CHECK(hipFree(large_device));
  }
  HIP_CHECK(hipHostFree(release));
}

// Runs each row of kInFlightDestroyCases that needs two devices, or each row that doesn't, in a
// child process running test_name.
void RunInFlightDestroyRows(const char* test_name, bool two_devices) {
  for (size_t i = 0; i < std::size(kInFlightDestroyCases); ++i) {
    if ((kInFlightDestroyCases[i].then == kOtherDevice) != two_devices) {
      continue;
    }
    INFO(kInFlightDestroyCases[i].description);
    hip::SpawnProc proc(getSelfExePath());
    proc.setEnv(kInFlightDestroyRowEnv, std::to_string(i));
    bool timed_out = false;
    const auto start = std::chrono::steady_clock::now();
    const int exit_code =
        RunInFlightDestroyChild(proc, test_name, kInFlightDestroyDeadlineSeconds, timed_out);
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    std::printf("row %zu: %.3f s exit %d: %s\n", i, elapsed.count(), exit_code,
                kInFlightDestroyCases[i].description);
    INFO("Exit code " << exit_code);
    INFO("Killed after " << kInFlightDestroyDeadlineSeconds << " s (deadlock): " << timed_out);
    CHECK(!timed_out);
    CHECK(exit_code == 0);
  }
}

}  // namespace

/**
 * Test Description
 * ------------------------
 *    - Destroys a graph exec while its launch is still in flight. The launch then holds the
 *      last reference, so the exec is destroyed when the launch completes. Graph memory
 *      mappings must not be released from the runtime's completion thread, which would wait
 *      for itself (deadlock).
 *    - hipGraphExecDestroy must not wait for the launch: the last launch is released only
 *      after hipGraphExecDestroy returns.
 *    - Regression rows: a 64 MiB pageable null-stream hipMemcpy right after the destroy. On
 *      gfx90x (not gfx90a) ROCr defers SDMA copies whose dependencies are pending to its async
 *      events thread, so a wait there for queue work deadlocks with the copy.
 *    - Positive rows: the destroyed exec is reclaimed without another graph call, and
 *      hipGraphLaunch returns while the null stream waits for the host.
 *    - Corner rows: hipDeviceReset after an in-flight destroy, and while the launch is still in
 *      flight, then a new graph launch.
 *    - Synchronizing before the destroy doesn't avoid it: the launch completion callback can
 *      still hold the last reference after hipStreamSynchronize returns.
 *    - Each row runs in a child process that is killed after a deadline, so a deadlock fails
 *      the row instead of hanging the test.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExecDestroy.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.18
 */
HIP_TEST_CASE(Unit_hipGraphExecDestroy_Positive_InFlight) {
  if (const char* row = std::getenv(kInFlightDestroyRowEnv)) {
    RunInFlightDestroyCase(kInFlightDestroyCases[std::atoi(row)]);
    return;
  }
  RunInFlightDestroyRows("Unit_hipGraphExecDestroy_Positive_InFlight", false);
}

/**
 * Test Description
 * ------------------------
 *    - While destroying an exec that was destroyed in flight waits on device 0,
 *      hipDeviceGraphMemTrim and hipDeviceReset on device 1 return.
 *    - The row runs in a child process that is killed after a deadline.
 * Test source
 * ------------------------
 *    - unit/graph/hipGraphExecDestroy.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.18
 *    - Two devices
 */
HIP_TEST_CASE(Unit_hipGraphExecDestroy_Positive_InFlight_TwoDevices) {
  if (const char* row = std::getenv(kInFlightDestroyRowEnv)) {
    RunInFlightDestroyCase(kInFlightDestroyCases[std::atoi(row)]);
    return;
  }
  if (HipTest::getDeviceCount() < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }
  RunInFlightDestroyRows("Unit_hipGraphExecDestroy_Positive_InFlight_TwoDevices", true);
}

/**
 * End doxygen group GraphTest.
 * @}
 */
