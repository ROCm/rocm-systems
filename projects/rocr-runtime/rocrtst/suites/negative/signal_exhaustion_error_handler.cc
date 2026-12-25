/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "suites/negative/signal_exhaustion_error_handler.h"

#include <sys/resource.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>

#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "common/helper_funcs.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"

namespace {
// KFD gives each process at most 4096 events and hsa_signal_create() consumes one per interrupt
// signal, so this is more than enough to run out of them.
constexpr uint32_t kMinSignalCount = 4096;
constexpr uint32_t kTargetSignalCount = 8192;
constexpr uint32_t kQueueSize = 1024;
// A kernel object address that is never mapped (it is below vm.mmap_min_addr), so the packet
// processor takes a page fault when it fetches the kernel descriptor.
constexpr uint64_t kUnmappedKernelObject = 0x1000;
// How long to wait for the exception to be reported before giving up.
constexpr int kCallbackTimeoutMs = 30000;
// How long the parent waits for the child, which includes the callback wait above and the runtime
// shutdown after the GPU fault.
constexpr int kChildTimeoutMs = 120000;
constexpr int kChildPollMs = 10;
constexpr int kChildExitPass = 0;
constexpr int kChildExitFail = 1;
}  // namespace

namespace {
// Async handler for the event-less signal check. Records that it ran and stops waiting.
bool EventlessSignalHandler(hsa_signal_value_t value, void* arg) {
  (void)value;
  reinterpret_cast<std::atomic<bool>*>(arg)->store(true);
  return false;
}
}  // namespace

SignalExhaustionErrorHandlerTest::SignalExhaustionErrorHandlerTest()
    : TestBase(), system_handler_registered_(false) {
  set_num_iteration(10);  // Number of iterations to execute of the main test;
                          // This is a default value which can be overridden
                          // on the command line.
  set_title("RocR System Error Handler With Exhausted Signal Events");
  set_description(
      "This test allocates more signals than KFD has events, subscribes to the system event "
      "handler, enqueues an invalid AQL dispatch packet and verifies that the resulting GPU "
      "exception is still reported to the system event handler. It guards against the async "
      "events thread no longer waiting on KFD events once some signals have no event.");

  memset(&aql(), 0, sizeof(hsa_kernel_dispatch_packet_t));
  set_kernel_file_name("dispatch_time_kernels.hsaco");
  set_kernel_name("empty_kernel");
  set_enable_interrupt(true);
}

SignalExhaustionErrorHandlerTest::~SignalExhaustionErrorHandlerTest() {}

void SignalExhaustionErrorHandlerTest::SetUp(void) {
  if (!checkPlatformFiltering()) return;

  // TestBase::SetUp() is intentionally skipped: it calls hsa_init(), and the runtime must only be
  // initialized in the forked child (see RunInChild()).
  //
  // Defensive check: if a previous test left HSA initialized in this process, the child would
  // inherit live runtime threads and fork() would be undefined. hsa_shut_down() returns
  // NOT_INITIALIZED if and only if no hsa_init() is outstanding.
  hsa_status_t probe = hsa_shut_down();
  if (probe != HSA_STATUS_ERROR_NOT_INITIALIZED) {
    ADD_FAILURE() << "A previous test left HSA initialized in this process (hsa_shut_down returned "
                  << probe << "); cannot fork safely.";
    test_skipped_ = true;
  }
}

void SignalExhaustionErrorHandlerTest::Run(void) {
  // TestBase::Run() is intentionally skipped, the work happens in the forked child.
}

void SignalExhaustionErrorHandlerTest::DisplayTestInfo(void) { TestBase::DisplayTestInfo(); }

void SignalExhaustionErrorHandlerTest::DisplayResults(void) const {}

void SignalExhaustionErrorHandlerTest::Close() {
  // TestBase::Close() is intentionally skipped, the parent never initialized HSA.
}

hsa_status_t SignalExhaustionErrorHandlerTest::SystemEventCallback(const hsa_amd_event_t* event,
                                                                   void* data) {
  CallbackData* cb_data = reinterpret_cast<CallbackData*>(data);

  // Ignore the other events, e.g. the shutdown event. Returning an error for them leaves the
  // runtime to its default action.
  if (event->event_type != HSA_AMD_GPU_MEMORY_FAULT_EVENT) return HSA_STATUS_ERROR;

  cb_data->fault_address = event->memory_fault.virtual_address;
  cb_data->fault_agent = event->memory_fault.agent.handle;
  cb_data->fault_reported = true;

  // The fault is handled here: the runtime must not abort the process.
  return HSA_STATUS_SUCCESS;
}

void SignalExhaustionErrorHandlerTest::RunOnAgent(hsa_agent_t gpu_agent) {
  // Create the executable, get symbol by name and load the code object. This is done before the
  // KFD events run out because freezing the executable needs a signal with an event.
  ASSERT_SUCCESS(rocrtst::LoadKernelFromObjFile(this, &gpu_agent));

  uint32_t queue_max = 0;
  ASSERT_SUCCESS(hsa_agent_get_info(gpu_agent, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_max));
  queue_max = (queue_max < kQueueSize) ? queue_max : kQueueSize;

  // 1) Use up the KFD events. The runtime falls back to signals without an event when it runs
  // out, so creation keeps succeeding.
  std::vector<hsa_signal_t> signals;
  signals.reserve(kTargetSignalCount);
  for (uint32_t i = 0; i < kTargetSignalCount; ++i) {
    hsa_signal_t signal;
    hsa_status_t status = hsa_signal_create(1, 0, nullptr, &signal);
    if (status == HSA_STATUS_ERROR_OUT_OF_RESOURCES) break;
    ASSERT_SUCCESS(status);
    ASSERT_NE(signal.handle, 0u);
    signals.push_back(signal);
  }
  if (verbosity() > 0) {
    std::cout << "Allocated " << signals.size() << " signals" << std::endl;
  }

  // The signals and the queue are released on every exit path so that a failed assertion does
  // not leave them behind.
  hsa_queue_t* queue = nullptr;
  MAKE_SCOPE_GUARD([&]() {
    if (queue != nullptr) hsa_queue_destroy(queue);
    for (auto& signal : signals) hsa_signal_destroy(signal);
    clear_code_object();
  });

  ASSERT_GE(signals.size(), kMinSignalCount)
      << "Not enough signals could be created to run out of KFD events";

  // 2) Subscribe to the system event handler. It cannot be unregistered, so do it once.
  if (!system_handler_registered_) {
    ASSERT_SUCCESS(hsa_amd_register_system_event_handler(SystemEventCallback, &cb_data_));
    system_handler_registered_ = true;
  }
  cb_data_.fault_reported = false;

  // 2b) The signals created after the events ran out have no KFD event, so they sit on the
  // signals list, which PrepareInterrupt polls. Store to one of them from the host and check
  // that its async handler runs, so a regression in that polling fallback fails this test.
  std::atomic<bool> eventless_fired{false};
  ASSERT_SUCCESS(hsa_amd_signal_async_handler(signals.back(), HSA_SIGNAL_CONDITION_EQ, 0,
                                              EventlessSignalHandler, &eventless_fired));
  hsa_signal_store_relaxed(signals.back(), 0);
  for (int waited_ms = 0; waited_ms < kCallbackTimeoutMs && !eventless_fired.load();
       waited_ms += 10) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(eventless_fired.load())
      << "Async handler on a signal without a KFD event was not called within " << kCallbackTimeoutMs
      << " ms";

  ASSERT_SUCCESS(hsa_queue_create(gpu_agent, queue_max, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, 0,
                                  0, &queue));

  // 3) Generate an exception with an invalid AQL dispatch packet: its kernel object does not point
  // to a mapped kernel descriptor, so the packet processor takes a page fault.
  hsa_kernel_dispatch_packet_t packet = {};
  packet.setup = 1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
  packet.workgroup_size_x = 1;
  packet.workgroup_size_y = 1;
  packet.workgroup_size_z = 1;
  packet.grid_size_x = 1;
  packet.grid_size_y = 1;
  packet.grid_size_z = 1;
  packet.kernel_object = kUnmappedKernelObject;

  const uint32_t queue_mask = queue->size - 1;
  uint64_t index = hsa_queue_load_write_index_relaxed(queue);
  hsa_queue_store_write_index_relaxed(queue, index + 1);

  rocrtst::WriteAQLToQueueLoc(queue, index, &packet);

  uint16_t header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
  header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;

  rocrtst::AtomicSetPacketHeader(
      header, packet.setup,
      &(reinterpret_cast<hsa_kernel_dispatch_packet_t*>(queue->base_address))[index & queue_mask]);

  // ring doorbell
  hsa_signal_store_relaxed(queue->doorbell_signal, index);

  // 4) Confirm that the system event handler is called
  for (int waited_ms = 0; waited_ms < kCallbackTimeoutMs && !cb_data_.fault_reported;
       waited_ms += 10) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  ASSERT_TRUE(cb_data_.fault_reported)
      << "System event handler was not called within " << kCallbackTimeoutMs
      << " ms after the exception was generated";
  ASSERT_EQ(cb_data_.fault_address.load(), kUnmappedKernelObject);
  ASSERT_EQ(cb_data_.fault_agent.load(), gpu_agent.handle);
}

bool SignalExhaustionErrorHandlerTest::RunInChild(void) {
  // The GPU exception can trigger a coredump. Disable it in the child only.
  struct rlimit rlimit_set;
  if (getrlimit(RLIMIT_CORE, &rlimit_set) == 0) {
    rlimit_set.rlim_cur = 0;
    if (setrlimit(RLIMIT_CORE, &rlimit_set)) perror("CHILD: Could not set core file size");
  }

  // Initialize the runtime and set up agents and pools.
  TestBase::SetUp();
  if (::testing::Test::HasFailure()) return false;
  EXPECT_SUCCESS(rocrtst::SetDefaultAgents(this));
  EXPECT_SUCCESS(rocrtst::SetPoolsTypical(this));
  if (::testing::Test::HasFailure()) return false;

  std::vector<hsa_agent_t> gpus;
  if (hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus) != HSA_STATUS_SUCCESS) {
    ADD_FAILURE() << "hsa_iterate_agents failed";
    return false;
  }
  if (gpus.empty()) {
    ADD_FAILURE() << "No GPU agent found";
    return false;
  }

  // The runtime removes its memory fault handler after the first fault, so only one fault can be
  // reported per process: use a single GPU.
  RunOnAgent(gpus[0]);

  // The fault leaves the process without any usable GPU queue, so nothing but the runtime
  // shutdown may run after RunOnAgent().
  TestBase::Close();
  return !::testing::Test::HasFailure();
}

/*
 * Test Name: TestSystemErrorHandlerAfterSignalExhaustion
 * Scope: Negative
 *
 * Purpose: Verifies that the runtime keeps listening for KFD events (and therefore reports GPU
 * exceptions to the system event handler) after the process has run out of KFD events.
 *
 * Test Description:
 * 1) Fork a child process: KFD evicts all the queues of a process that takes a GPU page fault and
 *    never restores them, so the fault must not happen in the gtest process
 * 2) In the child, allocate more than 4095 signals so that KFD runs out of events
 * 3) Subscribe to the system event handler
 * 4) Generate an exception by enqueueing an invalid AQL dispatch packet
 * 5) Confirm that the system event handler is called
 *
 * Expected Results: The system event handler is called with a memory fault event for the GPU and
 * for the address of the invalid kernel object, and the child exits successfully.
 */
void SignalExhaustionErrorHandlerTest::TestSystemErrorHandlerAfterSignalExhaustion(void) {
  // Do not let the child inherit and replay buffered output.
  fflush(stdout);
  fflush(stderr);
  std::cout.flush();

  pid_t child = fork();
  ASSERT_GE(child, 0) << "fork() failed: " << strerror(errno);

  if (child == 0) {
    bool passed = false;
    try {
      passed = RunInChild();
    } catch (...) {
      ADD_FAILURE() << "CHILD: unhandled exception escaped RunInChild()";
    }
    fflush(stdout);
    fflush(stderr);
    std::cout.flush();
    // Skip the static destructors and the gtest teardown of the forked copy.
    _exit(passed ? kChildExitPass : kChildExitFail);
  }

  int status = 0;
  pid_t reaped = 0;
  for (int elapsed_ms = 0; elapsed_ms < kChildTimeoutMs; elapsed_ms += kChildPollMs) {
    reaped = waitpid(child, &status, WNOHANG);
    if (reaped == child) break;
    // waitpid() can be interrupted by a signal, keep polling in that case.
    if (reaped < 0 && errno != EINTR) FAIL() << "waitpid() failed: " << strerror(errno);
    usleep(kChildPollMs * 1000);
  }

  if (reaped != child) {
    kill(child, SIGKILL);
    waitpid(child, &status, 0);
    FAIL() << "Child did not finish within " << kChildTimeoutMs << " ms";
  }

  if (WIFSIGNALED(status)) {
    FAIL() << "Child terminated by signal " << WTERMSIG(status) << " ("
           << strsignal(WTERMSIG(status)) << ")";
  }
  ASSERT_TRUE(WIFEXITED(status)) << "Child neither exited nor was signalled, status=" << status;
  EXPECT_EQ(kChildExitPass, WEXITSTATUS(status))
      << "Child failed with exit status " << WEXITSTATUS(status)
      << "; see the failure messages above.";
}
