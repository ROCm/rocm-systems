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
#include <fstream>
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

// The call the row makes right after hipGraphExecDestroy.
enum class UseAfterDestroy {
  kNone,
  kLaunch,  // hipGraphLaunch with the destroyed handle
  kUpload,  // hipGraphUpload with the destroyed handle
  // hipGraphInstantiate of the same graph. If it succeeds, the new exec is launched on the same
  // stream, so the destroyed exec is deleted while that launch is queued or running.
  kInstantiate,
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
  // hipDeviceReset, then a graph with the row's parallel branches is instantiated, launched and
  // synchronized.
  kDeviceReset,
  // hipDeviceReset while the launch is in flight. hipDeviceReset returns only after the exec is
  // destroyed (its user object is released), then a new graph launch works.
  kResetInFlight,
  // hipDeviceGraphMemTrim and hipDeviceReset on device 1 return while the launch on device 0 is
  // still in flight and its exec not destroyed. Needs 2 devices.
  kOtherDevice,
  // As kReclaimed, then another exec with the same nodes is launched and destroyed in flight.
  // It can take the internal streams the destroyed exec left.
  kReuseStreams,
  // As kReuseStreams, with 1 parallel branch: it needs fewer streams than a 3-branch exec left.
  kReuseNarrower,
  // As kReuseStreams, with kMaxSideBranches parallel branches: it needs more streams than a
  // 1-branch exec left.
  kReuseWider,
  // As kReuseStreams, kReuseCycleCount times in turn.
  kReuseCycles,
  // As kReclaimed, then hipDeviceGraphMemTrim leaves no graph memory reserved: the destroyed exec
  // returned its memory to the pool.
  kTrimToZero,
  // While the launch is in flight, another thread relaunches a second MemAlloc exec, whose cached
  // memory was freed behind a pending host function. The graph pool's lock is held while that
  // launch waits for the memory. The launch then completes, and the exec is destroyed while the
  // host function waits for the completion thread.
  kPoolWaitInFlight,
  // As kReclaimed, then kBurstExecs execs are in flight and destroyed at once, so they leave many
  // internal streams. hipDeviceSynchronize frees most of the memory those hold, and a new exec
  // runs.
  kSyncFreesStreams,
  // As kReuseCycles, while another thread calls hipDeviceSynchronize in a loop.
  kReuseDuringSync,
};

// Larger than the staging buffer, so the copy waits for its own earlier SDMA chunks while the
// launch is in flight. On gfx90x (not gfx90a) ROCr defers SDMA copies with pending
// dependencies to its async events thread, which is where the exec is destroyed.
constexpr size_t kLargeCopyBytes = 64 << 20;

// Row options, combined with |.
enum InFlightDestroyOption : unsigned {
  kNoOptions = 0,
  kMemAlloc = 1u << 0,           // the graph allocates its buffer with a MemAlloc node
  kMemFree = 1u << 1,            // ... and frees it with a MemFree node; otherwise hipFreeAsync
  kChildGraph = 1u << 2,         // the nodes are in a child graph of the launched graph
  kSyncFirst = 1u << 3,          // release and synchronize before hipGraphExecDestroy
  kGraphDestroyFirst = 1u << 4,  // hipGraphDestroy before hipGraphExecDestroy
  kTrimAfter = 1u << 5,          // hipDeviceGraphMemTrim right after hipGraphExecDestroy
  // Right after hipGraphExecDestroy, another stream queues a kernel that waits for the host and
  // a hipLaunchHostFunc. The row runs with GPU_MAX_HW_QUEUES=1, so the host function's barrier
  // sits on the HW queue every stream uses until the runtime's completion thread, where the exec
  // is destroyed, runs the host function.
  kHostFunc = 1u << 6,
  kMemAllocFree = kMemAlloc | kMemFree,
};

constexpr int kStoredValue = 42;
// The most independent kernel nodes a row adds besides its chain. With the chain they fill the
// runtime's default of 4 streams for one exec.
constexpr int kMaxSideBranches = 3;
constexpr int kReuseCycleCount = 8;
// Execs in flight at once in kSyncFreesStreams rows.
constexpr int kBurstExecs = 16;
// Resident memory a burst must add for its row to check that hipDeviceSynchronize frees it: 2 MiB
// for each internal stream. The runtime's default buffers take 8 MiB.
constexpr size_t kMinBurstKiB = kBurstExecs * kMaxSideBranches * 2048;

// The expected outcome of a row. In every row the child process also exits before the deadline.
struct Expected {
  hipError_t destroy;  // returned by hipGraphExecDestroy
  hipError_t use;      // returned by the row's UseAfterDestroy call; hipSuccess without one
  int value;           // in the output buffers after the launches queued before the destroy
};
// Every launch queued before the destroy runs to the end.
constexpr Expected kRuns = {hipSuccess, hipSuccess, kStoredValue};
// As kRuns, and the call with the destroyed handle is rejected.
constexpr Expected kHandleRejected = {hipSuccess, hipErrorInvalidValue, kStoredValue};
// As kRuns, and the graph can't be instantiated again: a graph with MemAlloc nodes has one exec.
constexpr Expected kInstantiateRefused = {hipSuccess, hipErrorNotSupported, kStoredValue};
// Nothing was launched, so nothing is stored.
constexpr Expected kNothingStored = {hipSuccess, hipSuccess, 0};

struct InFlightDestroyCase {
  const char* description;
  unsigned options;       // InFlightDestroyOption bits
  int side_branches;      // independent kernel nodes besides the chain: the exec then has
                          // internal streams
  int launches;           // launches queued before hipGraphExecDestroy
  UseAfterDestroy use;    // call right after hipGraphExecDestroy
  CopyAfterDestroy copy;  // null-stream hipMemcpy right after hipGraphExecDestroy
  AfterComplete then;     // checked after the launch completes
  Expected expected;
};

constexpr auto kNoUse = UseAfterDestroy::kNone;
constexpr auto kUseLaunch = UseAfterDestroy::kLaunch;
constexpr auto kUseUpload = UseAfterDestroy::kUpload;
constexpr auto kUseInstantiate = UseAfterDestroy::kInstantiate;
constexpr auto kNoCopy = CopyAfterDestroy::kNone;
constexpr auto kSmallD2H = CopyAfterDestroy::kSmallDeviceToHost;
constexpr auto kPageableH2D = CopyAfterDestroy::kPageableHostToDevice;
constexpr auto kPageableD2H = CopyAfterDestroy::kPageableDeviceToHost;
constexpr auto kNothing = AfterComplete::kNothing;
constexpr auto kReclaimed = AfterComplete::kReclaimed;
constexpr auto kGatedLaunch = AfterComplete::kLaunchBehindGatedNullStream;
constexpr auto kDeviceReset = AfterComplete::kDeviceReset;
constexpr auto kResetInFlight = AfterComplete::kResetInFlight;
constexpr auto kOtherDevice = AfterComplete::kOtherDevice;
constexpr auto kReuseStreams = AfterComplete::kReuseStreams;
constexpr auto kReuseNarrower = AfterComplete::kReuseNarrower;
constexpr auto kReuseWider = AfterComplete::kReuseWider;
constexpr auto kReuseCycles = AfterComplete::kReuseCycles;
constexpr auto kTrimToZero = AfterComplete::kTrimToZero;
constexpr auto kPoolWait = AfterComplete::kPoolWaitInFlight;
constexpr auto kSyncFrees = AfterComplete::kSyncFreesStreams;
constexpr auto kReuseDuringSync = AfterComplete::kReuseDuringSync;

// Columns: description, options, side_branches, launches, use, copy, then, expected.
const InFlightDestroyCase kInFlightDestroyCases[] = {
    {"positive: MemAlloc and MemFree nodes, destroyed while the launch is in flight", kMemAllocFree,
     0, 1, kNoUse, kNoCopy, kNothing, kRuns},
    {"baseline: MemAlloc and MemFree nodes, synchronized before destroy",
     kMemAllocFree | kSyncFirst, 0, 1, kNoUse, kNoCopy, kNothing, kRuns},
    {"positive: no MemAlloc node, destroyed while the launch is in flight", kNoOptions, 0, 1,
     kNoUse, kNoCopy, kNothing, kRuns},
    {"corner: MemAlloc node without MemFree, freed with hipFreeAsync after destroy", kMemAlloc, 0,
     1, kNoUse, kNoCopy, kNothing, kRuns},
    {"corner: hipGraphDestroy before hipGraphExecDestroy, both while in flight",
     kMemAllocFree | kGraphDestroyFirst, 0, 1, kNoUse, kNoCopy, kNothing, kRuns},
    {"corner: hipDeviceGraphMemTrim right after destroying an in-flight exec",
     kMemAllocFree | kTrimAfter, 0, 1, kNoUse, kNoCopy, kNothing, kRuns},
    {"corner: 4-byte null-stream hipMemcpy right after destroying an in-flight exec", kMemAllocFree,
     0, 1, kNoUse, kSmallD2H, kNothing, kRuns},
    {"regression: 64 MiB pageable H2D hipMemcpy right after destroying an in-flight exec",
     kMemAllocFree, 0, 1, kNoUse, kPageableH2D, kNothing, kRuns},
    {"regression: 64 MiB pageable D2H hipMemcpy right after destroying an in-flight exec",
     kMemAllocFree, 0, 1, kNoUse, kPageableD2H, kNothing, kRuns},
    {"regression: MemAlloc and MemFree in a child graph, 64 MiB pageable H2D after destroy",
     kMemAllocFree | kChildGraph, 0, 1, kNoUse, kPageableH2D, kNothing, kRuns},
    {"corner: synchronized before destroy, then 64 MiB pageable H2D hipMemcpy",
     kMemAllocFree | kSyncFirst, 0, 1, kNoUse, kPageableH2D, kNothing, kRuns},
    {"control: no MemAlloc node, 64 MiB pageable H2D hipMemcpy right after destroy", kNoOptions, 0,
     1, kNoUse, kPageableH2D, kNothing, kRuns},
    {"boundary: 8 launches, destroyed while the last is in flight", kMemAllocFree, 0, 8, kNoUse,
     kNoCopy, kNothing, kRuns},
    {"boundary: 8 launches, destroyed in flight, then 64 MiB pageable H2D hipMemcpy", kMemAllocFree,
     0, 8, kNoUse, kPageableH2D, kNothing, kRuns},
    {"positive: destroyed in flight, exec reclaimed after completion without another graph call",
     kMemAllocFree | kGraphDestroyFirst, 0, 1, kNoUse, kNoCopy, kReclaimed, kRuns},
    {"positive: destroyed in flight, then hipGraphLaunch behind a host-gated null-stream kernel",
     kMemAllocFree, 0, 1, kNoUse, kNoCopy, kGatedLaunch, kRuns},
    {"corner: destroyed in flight, then hipDeviceReset and a new graph launch", kMemAllocFree, 0, 1,
     kNoUse, kNoCopy, kDeviceReset, kRuns},
    {"corner: hipDeviceReset while the destroyed exec's launch is in flight",
     kMemAllocFree | kGraphDestroyFirst, 0, 1, kNoUse, kNoCopy, kResetInFlight, kRuns},
    {"regression: no MemAlloc node, parallel branch, host function pending on a shared HW queue",
     kGraphDestroyFirst | kHostFunc, 1, 1, kNoUse, kNoCopy, kReclaimed, kRuns},
    {"regression: MemAlloc and MemFree nodes, host function pending on a shared HW queue",
     kMemAllocFree | kGraphDestroyFirst | kHostFunc, 0, 1, kNoUse, kNoCopy, kReclaimed, kRuns},
    {"regression: MemAlloc nodes in a child graph, parallel branch, host function pending",
     kMemAllocFree | kChildGraph | kGraphDestroyFirst | kHostFunc, 1, 1, kNoUse, kNoCopy,
     kReclaimed, kRuns},
    {"control: no MemAlloc node, no parallel branch, host function pending on a shared HW queue",
     kGraphDestroyFirst | kHostFunc, 0, 1, kNoUse, kNoCopy, kReclaimed, kRuns},
    {"positive: parallel branch, destroyed in flight, then a new exec reuses its streams",
     kGraphDestroyFirst, 1, 1, kNoUse, kNoCopy, kReuseStreams, kRuns},
    {"boundary: parallel branch and MemAlloc nodes, 8 launches, destroyed in flight",
     kMemAllocFree | kGraphDestroyFirst, 1, 8, kNoUse, kNoCopy, kReclaimed, kRuns},
    {"negative: hipGraphLaunch with the destroyed handle while its launch is in flight",
     kMemAllocFree, 0, 1, kUseLaunch, kNoCopy, kNothing, kHandleRejected},
    {"negative: hipGraphUpload with the destroyed handle while its launch is in flight", kNoOptions,
     1, 1, kUseUpload, kNoCopy, kNothing, kHandleRejected},
    {"negative: hipGraphLaunch with the destroyed handle after its launch completed",
     kMemAllocFree | kSyncFirst, 0, 1, kUseLaunch, kNoCopy, kNothing, kHandleRejected},
    {"boundary: no launch, destroyed right after instantiate", kMemAllocFree | kGraphDestroyFirst,
     1, 0, kNoUse, kNoCopy, kReclaimed, kNothingStored},
    {"boundary: 3 parallel branches destroyed in flight, then an exec with 1 reuses a stream",
     kGraphDestroyFirst, 3, 1, kNoUse, kNoCopy, kReuseNarrower, kRuns},
    {"boundary: 1 parallel branch destroyed in flight, then an exec with 3 needs more streams",
     kGraphDestroyFirst, 1, 1, kNoUse, kNoCopy, kReuseWider, kRuns},
    {"boundary: 8 more execs with MemAlloc nodes and a parallel branch, each destroyed in flight",
     kMemAllocFree | kGraphDestroyFirst, 1, 1, kNoUse, kNoCopy, kReuseCycles, kRuns},
    {"regression: 3 parallel branches, host function pending on a shared HW queue",
     kGraphDestroyFirst | kHostFunc, 3, 1, kNoUse, kNoCopy, kReclaimed, kRuns},
    {"corner: parallel branch, destroyed in flight, then hipDeviceReset and a new parallel graph",
     kGraphDestroyFirst, 1, 1, kNoUse, kNoCopy, kDeviceReset, kRuns},
    {"corner: parallel branch and MemAlloc nodes, hipDeviceReset while the launch is in flight",
     kMemAllocFree | kGraphDestroyFirst, 1, 1, kNoUse, kNoCopy, kResetInFlight, kRuns},
    {"positive: MemAlloc exec destroyed in flight, then trim leaves no graph memory reserved",
     kMemAllocFree | kGraphDestroyFirst, 0, 1, kNoUse, kNoCopy, kTrimToZero, kRuns},
    {"baseline: MemAlloc exec synchronized before destroy, then trim leaves no graph memory",
     kMemAllocFree | kSyncFirst | kGraphDestroyFirst, 0, 1, kNoUse, kNoCopy, kTrimToZero, kRuns},
    {"negative: MemAlloc graph instantiated again while its destroyed exec is in flight",
     kMemAllocFree, 0, 1, kUseInstantiate, kNoCopy, kNothing, kInstantiateRefused},
    {"corner: parallel graph instantiated and launched again while its destroyed exec is in flight",
     kNoOptions, 1, 1, kUseInstantiate, kNoCopy, kNothing, kRuns},
    {"regression: destroyed in flight while the graph pool's lock is held by a launch waiting for "
     "memory freed behind a host function",
     kMemAllocFree | kGraphDestroyFirst, 0, 1, kNoUse, kNoCopy, kPoolWait, kRuns},
    {"regression: 16 execs with 3 parallel branches destroyed in flight, then hipDeviceSynchronize "
     "frees most of the memory their streams hold",
     kGraphDestroyFirst, 3, 1, kNoUse, kNoCopy, kSyncFrees, kRuns},
    {"corner: 8 more parallel execs destroyed in flight while another thread calls "
     "hipDeviceSynchronize",
     kGraphDestroyFirst, 3, 1, kNoUse, kNoCopy, kReuseDuringSync, kRuns},
    {"positive: trim and reset on device 1 while an exec destroyed on device 0 is in flight",
     kMemAllocFree | kGraphDestroyFirst, 0, 1, kNoUse, kNoCopy, kOtherDevice, kRuns},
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
void SetReclaimed(void* reclaimed) { static_cast<std::atomic<bool>*>(reclaimed)->store(true); }

// Moves a user object to graph that sets *reclaimed when it is released. An exec of the graph
// retains it, so that is when the graph and the exec are both destroyed.
void RetainReclaimFlag(hipGraph_t graph, std::atomic<bool>* reclaimed) {
  hipUserObject_t object = nullptr;
  HIP_CHECK(
      hipUserObjectCreate(&object, reclaimed, SetReclaimed, 1, hipUserObjectNoDestructorSync));
  HIP_CHECK(hipGraphRetainUserObject(graph, object, 1, hipGraphUserObjectMove));
}

// What the host function of kHostFunc rows saw when it ran.
struct HostFuncState {
  const std::atomic<bool>* reclaimed = nullptr;
  std::atomic<bool> ran{false};
  std::atomic<bool> ran_after_reclaim{false};
};

// Host function of kHostFunc rows: records that it ran, and whether the exec was already
// destroyed.
void SetHostFuncRan(void* state) {
  auto* s = static_cast<HostFuncState*>(state);
  s->ran_after_reclaim.store(s->reclaimed->load());
  s->ran.store(true);
}

// How long kHostFunc rows hold the host function's stream.
constexpr auto kHostFuncHold = std::chrono::seconds(1);

// Waits up to kReclaimDeadline for reclaimed, without HIP calls.
bool WaitReclaimed(const std::atomic<bool>& reclaimed) {
  const auto deadline = std::chrono::steady_clock::now() + kReclaimDeadline;
  while (!reclaimed.load() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return reclaimed.load();
}

// Instantiates a graph of count independent kernels. Kernel i stores kStoredValue to out[i].
// With reclaimed, *reclaimed is set when the graph and the exec are both destroyed.
void InstantiateStoreGraph(int* out, int count, hipGraph_t* graph, hipGraphExec_t* exec,
                           std::atomic<bool>* reclaimed = nullptr) {
  int value = kStoredValue;
  HIP_CHECK(hipGraphCreate(graph, 0));
  if (reclaimed != nullptr) {
    RetainReclaimFlag(*graph, reclaimed);
  }
  std::vector<int*> targets(count);
  for (int i = 0; i < count; ++i) {
    targets[i] = out + i;
    void* args[] = {&targets[i], &value};
    hipKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(InFlightDestroyStore);
    params.gridDim = dim3(1);
    params.blockDim = dim3(1);
    params.kernelParams = args;
    hipGraphNode_t node = nullptr;
    HIP_CHECK(hipGraphAddKernelNode(&node, *graph, nullptr, 0, &params));
  }
  HIP_CHECK(hipGraphInstantiate(exec, *graph, nullptr, nullptr, 0));
}

// Releases one launch: sets *release and waits until its InFlightDestroyWait clears it.
void ReleaseOneLaunch(int* release) {
  __atomic_store_n(release, 1, __ATOMIC_SEQ_CST);
  while (__atomic_load_n(release, __ATOMIC_SEQ_CST) != 0) {
    std::this_thread::yield();
  }
}

// The buffers of a row and the kernel arguments that point to them. The graphs of the row read
// the arguments from here, so it outlives them.
struct RowBuffers {
  int* release = nullptr;            // host memory the wait kernel polls
  int* output = nullptr;             // device memory the chain stores to
  int* side[kMaxSideBranches] = {};  // device memory, one int for each parallel branch
  long long timeout_ticks = 0;       // of the wait kernel
  int value = kStoredValue;
};

// Adds the alloc -> wait -> store -> copy -> free chain of a row to graph, and side_branches
// kernels beside it that store to b->side. Sets *target to the buffer the chain stores to.
void AddInFlightDestroyNodes(unsigned options, int side_branches, hipGraph_t graph, int device,
                             RowBuffers* b, int** target) {
  hipGraphNode_t last = nullptr;
  *target = b->output;
  if (options & kMemAlloc) {
    hipMemAllocNodeParams alloc_params{};
    alloc_params.poolProps.allocType = hipMemAllocationTypePinned;
    alloc_params.poolProps.location.type = hipMemLocationTypeDevice;
    alloc_params.poolProps.location.id = device;
    alloc_params.bytesize = sizeof(int);
    HIP_CHECK(hipGraphAddMemAllocNode(&last, graph, nullptr, 0, &alloc_params));
    *target = static_cast<int*>(alloc_params.dptr);
  }

  // Keeps the launch in flight until the host releases it.
  void* wait_args[] = {&b->release, &b->timeout_ticks};
  hipKernelNodeParams wait_params{};
  wait_params.func = reinterpret_cast<void*>(InFlightDestroyWait);
  wait_params.gridDim = dim3(1);
  wait_params.blockDim = dim3(1);
  wait_params.kernelParams = wait_args;
  hipGraphNode_t wait_node = nullptr;
  HIP_CHECK(
      hipGraphAddKernelNode(&wait_node, graph, last ? &last : nullptr, last ? 1 : 0, &wait_params));
  last = wait_node;

  void* store_args[] = {target, &b->value};
  hipKernelNodeParams store_params{};
  store_params.func = reinterpret_cast<void*>(InFlightDestroyStore);
  store_params.gridDim = dim3(1);
  store_params.blockDim = dim3(1);
  store_params.kernelParams = store_args;
  hipGraphNode_t store_node = nullptr;
  HIP_CHECK(hipGraphAddKernelNode(&store_node, graph, &last, 1, &store_params));
  last = store_node;

  for (int i = 0; i < side_branches; ++i) {
    void* side_args[] = {&b->side[i], &b->value};
    hipKernelNodeParams side_params = store_params;
    side_params.kernelParams = side_args;
    hipGraphNode_t side_node = nullptr;
    HIP_CHECK(hipGraphAddKernelNode(&side_node, graph, nullptr, 0, &side_params));
  }

  if (options & kMemAlloc) {
    hipGraphNode_t copy_node = nullptr;
    HIP_CHECK(hipGraphAddMemcpyNode1D(&copy_node, graph, &last, 1, b->output, *target, sizeof(int),
                                      hipMemcpyDeviceToDevice));
    last = copy_node;
    if (options & kMemFree) {
      hipGraphNode_t free_node = nullptr;
      HIP_CHECK(hipGraphAddMemFreeNode(&free_node, graph, &last, 1, *target));
    }
  }
}

// Creates the graph of a row: its nodes, in a child graph with kChildGraph.
hipGraph_t CreateInFlightDestroyGraph(unsigned options, int side_branches, int device,
                                      RowBuffers* b, int** target) {
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  if (options & kChildGraph) {
    hipGraph_t child = nullptr;
    HIP_CHECK(hipGraphCreate(&child, 0));
    AddInFlightDestroyNodes(options, side_branches, child, device, b, target);
    hipGraphNode_t child_node = nullptr;
    HIP_CHECK(hipGraphAddChildGraphNode(&child_node, graph, nullptr, 0, child));
    HIP_CHECK(hipGraphDestroy(child));
  } else {
    AddInFlightDestroyNodes(options, side_branches, graph, device, b, target);
  }
  return graph;
}

// Zeroes the output buffer and the first side_branches side buffers.
void ClearOutputs(const RowBuffers& b, int side_branches) {
  HIP_CHECK(hipMemset(b.output, 0, sizeof(int)));
  for (int i = 0; i < side_branches; ++i) {
    HIP_CHECK(hipMemset(b.side[i], 0, sizeof(int)));
  }
}

// Checks that the output buffer and the first side_branches side buffers hold expected.
void CheckOutputs(const RowBuffers& b, int side_branches, int expected) {
  int result = ~expected;
  HIP_CHECK(hipMemcpy(&result, b.output, sizeof(int), hipMemcpyDeviceToHost));
  REQUIRE(result == expected);
  for (int i = 0; i < side_branches; ++i) {
    INFO("Side branch " << i);
    result = ~expected;
    HIP_CHECK(hipMemcpy(&result, b.side[i], sizeof(int), hipMemcpyDeviceToHost));
    REQUIRE(result == expected);
  }
}

// Runs cycles graphs with the row's nodes and side_branches parallel branches, one after
// another. Each exec is destroyed while its launch is in flight and reclaimed before the next is
// instantiated, so the next can take the internal streams it left.
void RunReuseCycles(const InFlightDestroyCase& c, int side_branches, int cycles, int device,
                    hipStream_t stream, RowBuffers* b) {
  for (int i = 0; i < cycles; ++i) {
    INFO("Reuse cycle " << i);
    ClearOutputs(*b, side_branches);
    int* target = nullptr;
    hipGraph_t graph = CreateInFlightDestroyGraph(c.options, side_branches, device, b, &target);
    std::atomic<bool> reclaimed{false};
    RetainReclaimFlag(graph, &reclaimed);
    hipGraphExec_t graph_exec = nullptr;
    HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    HIP_CHECK(hipGraphLaunch(graph_exec, stream));
    HIP_CHECK(hipGraphDestroy(graph));
    HIP_CHECK(hipGraphExecDestroy(graph_exec));
    ReleaseOneLaunch(b->release);
    HIP_CHECK(hipStreamSynchronize(stream));
    CheckOutputs(*b, side_branches, kStoredValue);
    REQUIRE(WaitReclaimed(reclaimed));
  }
}

// Checks that a graph with side_branches + 1 independent kernels, instantiated after
// hipDeviceReset, runs.
void CheckStoreGraphAfterReset(int side_branches) {
  const int count = side_branches + 1;
  int* out = nullptr;
  HIP_CHECK(hipMalloc(&out, count * sizeof(int)));
  HIP_CHECK(hipMemset(out, 0, count * sizeof(int)));
  hipGraph_t store_graph = nullptr;
  hipGraphExec_t store_exec = nullptr;
  InstantiateStoreGraph(out, count, &store_graph, &store_exec);
  HIP_CHECK(hipGraphLaunch(store_exec, nullptr));
  HIP_CHECK(hipStreamSynchronize(nullptr));
  std::vector<int> result(count, 0);
  HIP_CHECK(hipMemcpy(result.data(), out, count * sizeof(int), hipMemcpyDeviceToHost));
  REQUIRE(result == std::vector<int>(count, kStoredValue));
  HIP_CHECK(hipGraphExecDestroy(store_exec));
  HIP_CHECK(hipGraphDestroy(store_graph));
  HIP_CHECK(hipFree(out));
}

// This process's resident memory in KiB, which includes the kernel argument and staging buffers of
// every stream when they are in host memory. Returns 0 where it can't be read.
size_t ResidentKiB() {
  size_t kib = 0;
#if HT_LINUX
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    if (std::sscanf(line.c_str(), "VmRSS: %zu", &kib) == 1) {
      break;
    }
  }
#endif
  return kib;
}

// kSyncFreesStreams: destroys kBurstExecs execs with side_branches + 1 parallel kernels while all
// of them are in flight, then checks that hipDeviceSynchronize frees the memory they left.
void RunBurstThenSync(int side_branches, hipStream_t stream, RowBuffers* b) {
  const int count = side_branches + 1;
  int* out = nullptr;
  HIP_CHECK(hipMalloc(&out, kBurstExecs * count * sizeof(int)));
  HIP_CHECK(hipMemset(out, 0, kBurstExecs * count * sizeof(int)));
  HIP_CHECK(hipDeviceSynchronize());
  const size_t before = ResidentKiB();

  // Holds every launch of the burst back.
  hipLaunchKernelGGL(InFlightDestroyWait, dim3(1), dim3(1), 0, stream, b->release,
                     b->timeout_ticks);
  HIP_CHECK(hipGetLastError());
  std::vector<std::atomic<bool>> reclaimed(kBurstExecs);
  for (int i = 0; i < kBurstExecs; ++i) {
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    InstantiateStoreGraph(out + i * count, count, &graph, &exec, &reclaimed[i]);
    HIP_CHECK(hipGraphLaunch(exec, stream));
    HIP_CHECK(hipGraphDestroy(graph));
    HIP_CHECK(hipGraphExecDestroy(exec));
  }
  ReleaseOneLaunch(b->release);
  HIP_CHECK(hipStreamSynchronize(stream));
  for (const auto& flag : reclaimed) {
    REQUIRE(WaitReclaimed(flag));
  }
  const size_t burst = ResidentKiB();
  HIP_CHECK(hipDeviceSynchronize());
  const size_t after = ResidentKiB();
  std::printf("resident MiB: before %zu, after the burst %zu, after hipDeviceSynchronize %zu\n",
              before >> 10, burst >> 10, after >> 10);
  // A runtime that frees the streams with the execs, or keeps their buffers in device memory, has
  // little to free here.
  if (burst > before + kMinBurstKiB) {
    REQUIRE(after < before + (burst - before) / 2);
  }

  std::vector<int> result(kBurstExecs * count, 0);
  HIP_CHECK(hipMemcpy(result.data(), out, result.size() * sizeof(int), hipMemcpyDeviceToHost));
  REQUIRE(result == std::vector<int>(result.size(), kStoredValue));
  HIP_CHECK(hipFree(out));
}

// Graph memory of the second exec of kPoolWaitInFlight. More than 9/8 of the row's allocation,
// so the pool doesn't hand it the row's memory.
constexpr size_t kPoolWaitBytes = 16 << 20;

// The host function of kPoolWaitInFlight.
void SetFlag(void* flag) { static_cast<std::atomic<bool>*>(flag)->store(true); }

// kPoolWaitInFlight: releases the row's in-flight launch while the graph pool's lock is held by a
// launch that waits for memory freed behind a pending host function.
void RunPoolWaitInFlight(int device, RowBuffers* b) {
  hipStream_t gated = nullptr;
  hipStream_t relaunch = nullptr;
  HIP_CHECK(hipStreamCreateWithFlags(&gated, hipStreamNonBlocking));
  HIP_CHECK(hipStreamCreateWithFlags(&relaunch, hipStreamNonBlocking));
  // alloc -> store -> free. Each launch after the first asks the pool for the same memory.
  hipGraph_t graph = nullptr;
  HIP_CHECK(hipGraphCreate(&graph, 0));
  hipMemAllocNodeParams alloc_params{};
  alloc_params.poolProps.allocType = hipMemAllocationTypePinned;
  alloc_params.poolProps.location.type = hipMemLocationTypeDevice;
  alloc_params.poolProps.location.id = device;
  alloc_params.bytesize = kPoolWaitBytes;
  hipGraphNode_t alloc = nullptr;
  HIP_CHECK(hipGraphAddMemAllocNode(&alloc, graph, nullptr, 0, &alloc_params));
  int* out = static_cast<int*>(alloc_params.dptr);
  int value = kStoredValue;
  void* args[] = {&out, &value};
  hipKernelNodeParams store_params{};
  store_params.func = reinterpret_cast<void*>(InFlightDestroyStore);
  store_params.gridDim = dim3(1);
  store_params.blockDim = dim3(1);
  store_params.kernelParams = args;
  hipGraphNode_t store = nullptr;
  HIP_CHECK(hipGraphAddKernelNode(&store, graph, &alloc, 1, &store_params));
  hipGraphNode_t free_node = nullptr;
  HIP_CHECK(hipGraphAddMemFreeNode(&free_node, graph, &store, 1, out));
  hipGraphExec_t exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphLaunch(exec, gated));
  HIP_CHECK(hipStreamSynchronize(gated));

  // The kernel holds the host function back; the launch after it frees its memory behind both.
  int* hold = nullptr;
  HIP_CHECK(hipHostMalloc(&hold, sizeof(int)));
  *hold = 0;
  hipLaunchKernelGGL(InFlightDestroyWait, dim3(1), dim3(1), 0, gated, hold, b->timeout_ticks);
  HIP_CHECK(hipGetLastError());
  std::atomic<bool> host_func_ran{false};
  HIP_CHECK(hipLaunchHostFunc(gated, SetFlag, &host_func_ran));
  HIP_CHECK(hipGraphLaunch(exec, gated));

  // This launch waits for the memory with the pool's lock held. No HIP_CHECK off the main thread.
  hipError_t relaunched = hipErrorUnknown;
  std::thread relauncher([&] {
    relaunched = hipSetDevice(device);
    if (relaunched == hipSuccess) {
      relaunched = hipGraphLaunch(exec, relaunch);
    }
  });
  std::this_thread::sleep_for(kInFlightDestroyReleaseDelay);
  // The row's exec is destroyed when this launch completes, before the host function can run.
  ReleaseOneLaunch(b->release);
  std::this_thread::sleep_for(kInFlightDestroyReleaseDelay);
  ReleaseOneLaunch(hold);
  relauncher.join();
  HIP_CHECK(hipStreamSynchronize(relaunch));
  HIP_CHECK(hipStreamSynchronize(gated));
  REQUIRE(relaunched == hipSuccess);
  REQUIRE(host_func_ran.load());

  HIP_CHECK(hipGraphExecDestroy(exec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipStreamDestroy(relaunch));
  HIP_CHECK(hipStreamDestroy(gated));
  HIP_CHECK(hipHostFree(hold));
}

void RunInFlightDestroyCase(const InFlightDestroyCase& c) {
  INFO(c.description);
  REQUIRE(c.side_branches <= kMaxSideBranches);
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  int device_count = 0;
  HIP_CHECK(hipGetDeviceCount(&device_count));
  if (c.then == kOtherDevice) {
    // The parent test skips the row with fewer devices.
    REQUIRE(device_count >= 2);
  }

  RowBuffers b;
  HIP_CHECK(hipHostMalloc(&b.release, sizeof(int)));
  *b.release = 0;
  HIP_CHECK(hipMalloc(&b.output, sizeof(int)));
  // kReuseWider needs every side buffer.
  for (auto& side : b.side) {
    HIP_CHECK(hipMalloc(&side, sizeof(int)));
  }
  ClearOutputs(b, kMaxSideBranches);
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamDefault));
  // Allocated before the launch, so the copy after hipGraphExecDestroy is the only new work.
  std::vector<char> large_host;
  void* large_device = nullptr;
  if (c.copy == kPageableH2D || c.copy == kPageableD2H) {
    large_host.assign(kLargeCopyBytes, 1);
    HIP_CHECK(hipMalloc(&large_device, kLargeCopyBytes));
  }

  // The wait timeout is longer than the child deadline, so it cannot end a deadlock before the
  // watchdog sees it.
  b.timeout_ticks = 2LL * kInFlightDestroyDeadlineSeconds * 1000000 * SpinTicksPerUs();
  int* target = nullptr;
  hipGraph_t graph = CreateInFlightDestroyGraph(c.options, c.side_branches, device, &b, &target);

  std::atomic<bool> reclaimed{false};
  RetainReclaimFlag(graph, &reclaimed);

  hipGraphExec_t graph_exec = nullptr;
  HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

  // Releases every launch but the last from another thread: a repeat launch of a graph with
  // MemAlloc nodes may wait for the previous launch.
  std::thread releaser([release = b.release, launches = c.launches] {
    for (int i = 1; i < launches; ++i) {
      ReleaseOneLaunch(release);
    }
  });
  for (int i = 0; i < c.launches; ++i) {
    HIP_CHECK(hipGraphLaunch(graph_exec, stream));
  }
  releaser.join();
  const bool in_flight = c.launches > 0 && !(c.options & kSyncFirst);
  if (c.launches > 0 && !in_flight) {
    ReleaseOneLaunch(b.release);
    HIP_CHECK(hipStreamSynchronize(stream));
  }
  if (c.options & kGraphDestroyFirst) {
    HIP_CHECK(hipGraphDestroy(graph));
  }
  // The last launch is released only after hipGraphExecDestroy returns: it must not wait for
  // the launch.
  const hipError_t destroy = hipGraphExecDestroy(graph_exec);
  // The handle is invalid from here on, also while the launch still holds the exec.
  hipError_t use = hipSuccess;
  hipGraphExec_t second_exec = nullptr;
  int releases = 1;
  switch (c.use) {
    case kNoUse:
      break;
    case kUseLaunch:
      use = hipGraphLaunch(graph_exec, stream);
      break;
    case kUseUpload:
      use = hipGraphUpload(graph_exec, stream);
      break;
    case kUseInstantiate:
      use = hipGraphInstantiate(&second_exec, graph, nullptr, nullptr, 0);
      if (use == hipSuccess) {
        HIP_CHECK(hipGraphLaunch(second_exec, stream));
        releases = 2;
      }
      break;
  }
  std::thread last_releaser;
  // kOtherDevice and kPoolWait release the launch themselves.
  if (in_flight && c.then != kOtherDevice && c.then != kPoolWait) {
    last_releaser = std::thread([release = b.release, releases] {
      std::this_thread::sleep_for(kInFlightDestroyReleaseDelay);
      for (int i = 0; i < releases; ++i) {
        ReleaseOneLaunch(release);
      }
    });
  }
  hipStream_t host_func_stream = nullptr;
  int* host_func_hold = nullptr;
  HostFuncState host_func;
  host_func.reclaimed = &reclaimed;
  std::thread host_func_releaser;
  if (c.options & kHostFunc) {
    // The kernel holds the host function back until after the launch completes, so its barrier
    // is still on the shared HW queue when the exec is destroyed.
    HIP_CHECK(hipStreamCreateWithFlags(&host_func_stream, hipStreamNonBlocking));
    HIP_CHECK(hipHostMalloc(&host_func_hold, sizeof(int)));
    *host_func_hold = 0;
    hipLaunchKernelGGL(InFlightDestroyWait, dim3(1), dim3(1), 0, host_func_stream, host_func_hold,
                       b.timeout_ticks);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipLaunchHostFunc(host_func_stream, SetHostFuncRan, &host_func));
    host_func_releaser = std::thread([host_func_hold] {
      std::this_thread::sleep_for(kHostFuncHold);
      ReleaseOneLaunch(host_func_hold);
    });
  }
  if (c.then == kResetInFlight) {
    REQUIRE(destroy == c.expected.destroy);
    // The launch completes after kInFlightDestroyReleaseDelay. Reset frees every allocation, so
    // no other work may still use one, and nothing below is cleaned up.
    HIP_CHECK(hipDeviceReset());
    const bool reclaimed_at_reset = reclaimed.load();
    last_releaser.join();
    REQUIRE(reclaimed_at_reset);
    CheckStoreGraphAfterReset(c.side_branches);
    return;
  }
  if (c.then == kOtherDevice) {
    REQUIRE(destroy == c.expected.destroy);
    // The launch on device 0 waits for the host until after these calls, so its exec is not
    // destroyed yet: they must not wait for it.
    const int other = (device + 1) % device_count;
    HIP_CHECK(hipDeviceGraphMemTrim(other));
    HIP_CHECK(hipSetDevice(other));
    HIP_CHECK(hipDeviceReset());
    HIP_CHECK(hipSetDevice(device));
    REQUIRE(!reclaimed.load());
    ReleaseOneLaunch(b.release);
    HIP_CHECK(hipStreamSynchronize(stream));
    REQUIRE(WaitReclaimed(reclaimed));
    CheckOutputs(b, c.side_branches, c.expected.value);
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipFree(b.output));
    for (int* side : b.side) {
      HIP_CHECK(hipFree(side));
    }
    HIP_CHECK(hipHostFree(b.release));
    return;
  }
  if (c.then == kPoolWait) {
    RunPoolWaitInFlight(device, &b);
  }
  if (c.options & kTrimAfter) {
    HIP_CHECK(hipDeviceGraphMemTrim(device));
  }
  switch (c.copy) {
    case kNoCopy:
      break;
    case kSmallD2H: {
      int copied = 0;
      HIP_CHECK(hipMemcpy(&copied, b.output, sizeof(int), hipMemcpyDeviceToHost));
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
  if (c.launches > 0 && (c.options & kMemAlloc) && !(c.options & kMemFree)) {
    HIP_CHECK(hipFreeAsync(target, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
  }

  REQUIRE(destroy == c.expected.destroy);
  REQUIRE(use == c.expected.use);
  CheckOutputs(b, c.side_branches, c.expected.value);
  if (second_exec != nullptr) {
    HIP_CHECK(hipGraphExecDestroy(second_exec));
  }

  switch (c.then) {
    case kNothing:
      break;
    case kReclaimed:
      // No HIP calls while waiting: the exec must be destroyed without another graph call.
      REQUIRE(WaitReclaimed(reclaimed));
      break;
    case kReuseStreams:
      REQUIRE(WaitReclaimed(reclaimed));
      RunReuseCycles(c, c.side_branches, 1, device, stream, &b);
      break;
    case kReuseNarrower:
      REQUIRE(WaitReclaimed(reclaimed));
      RunReuseCycles(c, 1, 1, device, stream, &b);
      break;
    case kReuseWider:
      REQUIRE(WaitReclaimed(reclaimed));
      RunReuseCycles(c, kMaxSideBranches, 1, device, stream, &b);
      break;
    case kReuseCycles:
      REQUIRE(WaitReclaimed(reclaimed));
      RunReuseCycles(c, c.side_branches, kReuseCycleCount, device, stream, &b);
      break;
    case kSyncFrees:
      REQUIRE(WaitReclaimed(reclaimed));
      RunBurstThenSync(c.side_branches, stream, &b);
      RunReuseCycles(c, c.side_branches, 1, device, stream, &b);
      break;
    case kReuseDuringSync: {
      REQUIRE(WaitReclaimed(reclaimed));
      std::atomic<bool> stop{false};
      // No HIP_CHECK off the main thread.
      hipError_t synced = hipErrorUnknown;
      std::thread synchronizer([&] {
        synced = hipSetDevice(device);
        while (synced == hipSuccess && !stop.load()) {
          synced = hipDeviceSynchronize();
        }
      });
      RunReuseCycles(c, c.side_branches, kReuseCycleCount, device, stream, &b);
      stop.store(true);
      synchronizer.join();
      REQUIRE(synced == hipSuccess);
      break;
    }
    case kTrimToZero: {
      REQUIRE(WaitReclaimed(reclaimed));
      HIP_CHECK(hipDeviceGraphMemTrim(device));
      size_t reserved = 1;
      HIP_CHECK(
          hipDeviceGetGraphMemAttribute(device, hipGraphMemAttrReservedMemCurrent, &reserved));
      REQUIRE(reserved == 0);
      break;
    }
    case kGatedLaunch: {
      hipStream_t non_blocking = nullptr;
      HIP_CHECK(hipStreamCreateWithFlags(&non_blocking, hipStreamNonBlocking));
      HIP_CHECK(hipMemset(b.output, 0, sizeof(int)));
      // The store graph runs on a stream that doesn't wait for the null stream.
      HIP_CHECK(hipStreamSynchronize(nullptr));
      hipGraph_t store_graph = nullptr;
      hipGraphExec_t store_exec = nullptr;
      InstantiateStoreGraph(b.output, 1, &store_graph, &store_exec);
      hipLaunchKernelGGL(InFlightDestroyWait, dim3(1), dim3(1), 0, nullptr, b.release,
                         b.timeout_ticks);
      HIP_CHECK(hipGetLastError());
      // The null stream now waits for the host, which releases it only after the launch returns.
      HIP_CHECK(hipGraphLaunch(store_exec, non_blocking));
      HIP_CHECK(hipStreamSynchronize(non_blocking));
      ReleaseOneLaunch(b.release);
      HIP_CHECK(hipStreamSynchronize(nullptr));
      CheckOutputs(b, 0, kStoredValue);
      HIP_CHECK(hipGraphExecDestroy(store_exec));
      HIP_CHECK(hipGraphDestroy(store_graph));
      HIP_CHECK(hipStreamDestroy(non_blocking));
      break;
    }
    case kDeviceReset: {
      // Reset frees every allocation and stream, so nothing below is cleaned up.
      HIP_CHECK(hipDeviceReset());
      CheckStoreGraphAfterReset(c.side_branches);
      return;
    }
    case kPoolWait:
      REQUIRE(WaitReclaimed(reclaimed));
      break;
    case kResetInFlight:
    case kOtherDevice:
      break;
  }

  if (c.options & kHostFunc) {
    // The kernel holding the host function back waits for kHostFuncHold, longer than the
    // launch, so the exec must be destroyed while the host function is still pending. Other HIP
    // calls may queue behind it on the shared HW queue, so the order is recorded instead.
    host_func_releaser.join();
    HIP_CHECK(hipStreamSynchronize(host_func_stream));
    REQUIRE(host_func.ran.load());
    REQUIRE(host_func.ran_after_reclaim.load());
    HIP_CHECK(hipStreamDestroy(host_func_stream));
    HIP_CHECK(hipHostFree(host_func_hold));
  }

  if (!(c.options & kGraphDestroyFirst)) {
    HIP_CHECK(hipGraphDestroy(graph));
  }
  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipFree(b.output));
  for (int* side : b.side) {
    HIP_CHECK(hipFree(side));
  }
  if (large_device != nullptr) {
    HIP_CHECK(hipFree(large_device));
  }
  HIP_CHECK(hipHostFree(b.release));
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
    if (kInFlightDestroyCases[i].options & kHostFunc) {
      // Every stream, including the runtime's internal graph streams, shares one HW queue.
      proc.setEnv("GPU_MAX_HW_QUEUES", "1");
    }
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
 *      last reference, so the exec is destroyed on the runtime's completion thread when the
 *      launch completes. Nothing on that path may wait for GPU work that needs that thread
 *      (deadlock): graph memory unmaps, and finishing or destroying the exec's streams.
 *    - hipGraphExecDestroy must not wait for the launch: the last launch is released only
 *      after hipGraphExecDestroy returns.
 *    - Regression rows: a 64 MiB pageable null-stream hipMemcpy right after the destroy. On
 *      gfx90x (not gfx90a) ROCr defers SDMA copies whose dependencies are pending to its async
 *      events thread. Other rows queue a hipLaunchHostFunc on a HW queue shared with the
 *      exec's streams (GPU_MAX_HW_QUEUES=1), with or without MemAlloc nodes, on all GPUs.
 *    - Positive rows: the destroyed exec is reclaimed without another graph call, a new exec
 *      reuses its streams, hipGraphLaunch returns while the null stream waits for the host, and
 *      hipDeviceGraphMemTrim then leaves no graph memory reserved.
 *    - Negative rows: hipGraphLaunch and hipGraphUpload with the destroyed handle return
 *      hipErrorInvalidValue, also while the launch still holds the exec. A graph with MemAlloc
 *      nodes can't be instantiated again (hipErrorNotSupported).
 *    - Boundary rows: no launch, 8 launches, 8 execs in turn, and a next exec that needs fewer
 *      or more internal streams than the destroyed one left.
 *    - Regression row: the exec is destroyed while another thread's launch holds the graph
 *      pool's lock, waiting for memory freed behind a host function.
 *    - Regression row: 16 execs in flight at once are destroyed. hipDeviceSynchronize then frees
 *      most of the memory of the internal streams they left.
 *    - Corner rows: hipDeviceReset after an in-flight destroy, and while the launch is still in
 *      flight, then a new graph launch. A graph instantiated and launched again while its
 *      destroyed exec is in flight. Execs destroyed in flight while another thread calls
 *      hipDeviceSynchronize.
 *    - Each row has a description and an expected outcome: the results of hipGraphExecDestroy
 *      and of the call after it, and the value the launches store.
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
 *    - While an exec destroyed in flight on device 0 is still waiting for its launch,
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
