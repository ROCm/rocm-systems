/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

#include "suites/functional/trap_handler_fault_test.h"
#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "common/platform_filter.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"

// Child-to-parent exit codes. 3 is distinct from the pass/fail/skip codes so
// that the parent can discover the GPU count without initializing HSA itself.
static const int kChildExitPass = 0;
static const int kChildExitFail = 1;
static const int kChildExitSkip = 2;
static const int kChildExitNoSuchGpu = 3;

// A VM fault has to travel through KFD's fault handling and the runtime's
// async event thread, so allow more headroom than a queue callback needs.
static const int kChildTimeoutMs = 30000;
static const int kChildPollMs = 10;

// Grace period to collect the child after SIGKILL. SIGKILL does not
// interrupt a process stuck in TASK_UNINTERRUPTIBLE state inside the kernel
// driver, so this wait is bounded too instead of blocking the whole suite.
static const int kChildKillGraceMs = 5000;

// The faulting dispatch itself; matches trap_handler_test.cc.
static const int kNumWorkItems = 64;

// How long the child waits for the fault event after ringing the doorbell.
static const int kFaultWaitMs = 15000;

namespace {

// Populated by the system event handler on the runtime's async event
// thread and read by the child's main thread after the flag is set.
// A real GPU can raise more than one system event for the same dispatch
// (e.g. a retry fault followed by the final one); claimed gates every
// field write so only the first event this process observes is recorded,
// keeping the result deterministic instead of a race between the two.
struct FaultObservation {
  std::atomic<bool> claimed{false};
  std::atomic<bool> fired{false};
  std::atomic<uint32_t> event_type{0xFFFFFFFFu};
  std::atomic<uint64_t> agent_handle{0};
  std::atomic<uint64_t> virtual_address{0};
  std::atomic<uint32_t> fault_reason_mask{0};
};

FaultObservation g_fault;

// Set by the queue error callback, for the cases where the exception is
// delivered as a queue error rather than as a system fault event.
struct QueueErrorObservation {
  std::atomic<bool> fired{false};
  std::atomic<hsa_status_t> status{HSA_STATUS_SUCCESS};
};

QueueErrorObservation g_queue_error;

// Returning HSA_STATUS_SUCCESS is what suppresses the std::abort() in
// core/runtime/runtime.cpp. Any other return value lets the process die.
hsa_status_t FaultEventHandler(const hsa_amd_event_t* event, void* data) {
  if (event == nullptr) return HSA_STATUS_ERROR;

  bool expected = false;
  if (!g_fault.claimed.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
    // A later event for the same dispatch; the first one already won.
    return HSA_STATUS_SUCCESS;
  }

  g_fault.event_type.store(static_cast<uint32_t>(event->event_type),
                           std::memory_order_relaxed);
  if (event->event_type == HSA_AMD_GPU_MEMORY_FAULT_EVENT) {
    g_fault.agent_handle.store(event->memory_fault.agent.handle, std::memory_order_relaxed);
    g_fault.virtual_address.store(event->memory_fault.virtual_address, std::memory_order_relaxed);
    g_fault.fault_reason_mask.store(event->memory_fault.fault_reason_mask,
                                    std::memory_order_relaxed);
  }
  g_fault.fired.store(true, std::memory_order_release);
  return HSA_STATUS_SUCCESS;
}

void QueueErrorCallback(hsa_status_t status, hsa_queue_t* queue, void* data) {
  g_queue_error.status.store(status, std::memory_order_relaxed);
  g_queue_error.fired.store(true, std::memory_order_release);
}

}  // namespace

TrapHandlerFaultTest::TrapHandlerFaultTest(void) : TestBase() {
  set_num_iteration(1);
  set_title("ROCr Trap Handler Fault Tests");
  set_description(
      "Verifies that a GPU memory violation is reported through the AMD "
      "system event handler, which is the only path on which a VM fault is "
      "observable, and that it carries the faulting agent and address.");
  set_kernel_file_name("trap_handler_test_kernels.hsaco");
}

TrapHandlerFaultTest::~TrapHandlerFaultTest(void) {}

void TrapHandlerFaultTest::SetUp(void) {
  // checkPlatformFiltering() makes no HSA calls (it only reads env vars and
  // platform_config.yaml), so running it here keeps the parent HSA-free.
  // Without it, platform_config.yaml blocked_tests entries for this test
  // would never apply.
  if (!checkPlatformFiltering()) return;

  // TestBase::SetUp() is intentionally skipped: it would hsa_init() in the
  // parent, but every HSA call in this test must happen inside the forked
  // child. Confirm no earlier test left the runtime initialized here.
  // hsa_shut_down() would be a destructive probe: it decrements the reference
  // count, so it would tear the runtime down rather than report on it.
  // hsa_iterate_agents() reports the same state with no side effect.
  hsa_status_t init_probe = hsa_iterate_agents(
      [](hsa_agent_t, void*) { return HSA_STATUS_INFO_BREAK; }, nullptr);
  if (init_probe != HSA_STATUS_ERROR_NOT_INITIALIZED) {
    ADD_FAILURE() << "Another rocrtst test left HSA initialized in this process; "
                  << "TrapHandlerFaultTest must fork before hsa_init().";
    test_skipped_ = true;
    return;
  }
}

void TrapHandlerFaultTest::Run(void) {
  // TestBase::Run() is intentionally skipped; it inspects parent HSA state.
}

void TrapHandlerFaultTest::Close(void) {
  // TestBase::Close() is intentionally skipped; the parent never init'd HSA.
}

void TrapHandlerFaultTest::DisplayTestInfo(void) { TestBase::DisplayTestInfo(); }

void TrapHandlerFaultTest::DisplayResults(void) const {
  std::cout << "\n=== Trap Handler Fault Test Results ===" << std::endl;
  std::cout << "GPUs tested: " << gpus_tested_ << std::endl;
  std::cout << "=======================================" << std::endl;
}

pid_t TrapHandlerFaultTest::RunFaultingDispatchInChild(size_t gpu_index,
                                                       const FaultCase& fault_case) {
  // Flush before forking: the child only ever leaves through _exit(), which
  // does not flush stdio, so anything still buffered here would be emitted
  // twice (once per process) or lost.
  fflush(stdout);
  fflush(stderr);

  pid_t pid = fork();
  if (pid < 0) return -1;
  if (pid != 0) return pid;

  // ---- child ----
  // Nothing below returns into gtest. ChildBody() ends in _exit() through
  // this wrapper on every path, including the C++ exception path: the
  // rocrtst kernel loaders throw on failure, and an escaped throw would be
  // caught by gtest in the child and leave a second process running the
  // remainder of the suite while holding the GPU.
  int child_result = kChildExitFail;
  try {
    child_result = ChildBody(gpu_index, fault_case);
  } catch (const std::exception& e) {
    fprintf(stderr, "CHILD: unhandled exception: %s\n", e.what());
    child_result = kChildExitFail;
  } catch (...) {
    fprintf(stderr, "CHILD: unhandled non-standard exception\n");
    child_result = kChildExitFail;
  }
  fflush(stdout);
  fflush(stderr);
  _exit(child_result);
}

int TrapHandlerFaultTest::ChildBody(size_t gpu_index, const FaultCase& fault_case) {
  hsa_status_t err = hsa_init();
  if (err != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "CHILD: hsa_init failed (%d)\n", err);
    return kChildExitFail;
  }

  // Register before any dispatch so the handler is in place when the
  // fault arrives. This is what keeps the runtime from aborting.
  err = hsa_amd_register_system_event_handler(FaultEventHandler, nullptr);
  if (err != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "CHILD: hsa_amd_register_system_event_handler failed (%d)\n", err);
    return kChildExitFail;
  }

  std::vector<hsa_agent_t> gpus;
  err = hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus);
  if (err != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "CHILD: hsa_iterate_agents(GPU) failed (%d)\n", err);
    return kChildExitFail;
  }
  // The parent counts GPUs by walking indices until this fires, so that it
  // never has to initialize HSA to learn how many there are. Every exit that
  // does not depend on gpu_index must come after this check, or the parent
  // would repeat it at every index.
  if (gpu_index >= gpus.size()) return kChildExitNoSuchGpu;

  std::vector<hsa_agent_t> cpus;
  err = hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus);
  if (err != HSA_STATUS_SUCCESS || cpus.empty()) {
    fprintf(stderr, "CHILD: no CPU agent visible; skipping\n");
    return kChildExitSkip;
  }

  hsa_agent_t gpu = gpus[gpu_index];
  char gpu_name[64] = {0};
  hsa_agent_get_info(gpu, HSA_AGENT_INFO_NAME, gpu_name);

  // gfx110X does not report an aperture violation to the queue or as a VM fault.
  if (strcmp(fault_case.kernel_name, "trap_aperture_violation") == 0 &&
      strncmp(gpu_name, "gfx110", 6) == 0) {
    fprintf(stdout, "CHILD: %s skipped (gfx110X aperture-hole exception not delivered)\n",
            gpu_name);
    return kChildExitSkip;
  }

  err = rocrtst::SetDefaultAgents(this);
  if (err != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "CHILD: SetDefaultAgents failed (%d)\n", err);
    return kChildExitFail;
  }
  err = rocrtst::SetPoolsTypical(this);
  if (err != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "CHILD: SetPoolsTypical failed (%d)\n", err);
    return kChildExitFail;
  }

  uint32_t queue_size = 0;
  err = hsa_agent_get_info(gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_size);
  if (err != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "CHILD: cannot get queue size (%d)\n", err);
    return kChildExitFail;
  }

  // Always supply the callback. Passing nullptr does not mean "no callback":
  // hsa_queue_create substitutes Queue::DefaultErrorHandler, which aborts on
  // any queue exception. A VM fault never reaches a callback, but an
  // unexpected queue exception would, and it must report rather than abort.
  hsa_queue_t* queue = nullptr;
  err = hsa_queue_create(gpu, queue_size, HSA_QUEUE_TYPE_SINGLE, QueueErrorCallback, nullptr, 0, 0,
                         &queue);
  if (err != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "CHILD: hsa_queue_create failed (%d)\n", err);
    return kChildExitFail;
  }

  hsa_amd_memory_pool_t kernarg_pool;
  err = hsa_amd_agent_iterate_memory_pools(cpus[0], rocrtst::GetKernArgMemoryPool, &kernarg_pool);
  if (err != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "CHILD: no kernarg pool (%d)\n", err);
    return kChildExitFail;
  }

  hsa_amd_memory_pool_t global_pool;
  err = hsa_amd_agent_iterate_memory_pools(cpus[0], rocrtst::GetGlobalMemoryPool, &global_pool);
  if (err != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "CHILD: no global pool (%d)\n", err);
    return kChildExitFail;
  }

  int* out_buffer = nullptr;
  err = hsa_amd_memory_pool_allocate(global_pool, kNumWorkItems * sizeof(int), 0,
                                     reinterpret_cast<void**>(&out_buffer));
  if (err != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "CHILD: cannot allocate output buffer (%d)\n", err);
    return kChildExitFail;
  }
  err = hsa_amd_agents_allow_access(1, &gpu, nullptr, out_buffer);
  if (err != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "CHILD: cannot grant GPU access to output buffer (%d)\n", err);
    return kChildExitFail;
  }
  memset(out_buffer, 0, kNumWorkItems * sizeof(int));

  // Pointer-sized kernel arguments, output buffer last. Any earlier argument
  // stays null, which is what makes trap_memory_violation fault.
  set_kernel_name(fault_case.kernel_name);
  err = rocrtst::LoadKernelFromObjFile(this, &gpu);
  if (err != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "CHILD: kernel %s not found (%d)\n", fault_case.kernel_name, err);
    return kChildExitFail;
  }

  // LoadKernelFromObjFile reports the descriptor's kernarg segment size,
  // which covers the implicit arguments as well. Never allocate less than the
  // explicit pointer arguments this test writes.
  const size_t explicit_bytes = fault_case.num_pointer_args * sizeof(void*);
  const size_t kernarg_bytes =
      kernarg_size() > explicit_bytes ? kernarg_size() : explicit_bytes;
  void* kern_args = nullptr;
  err = hsa_amd_memory_pool_allocate(kernarg_pool, kernarg_bytes, 0, &kern_args);
  if (err != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "CHILD: cannot allocate kernargs (%d)\n", err);
    return kChildExitFail;
  }
  err = hsa_amd_agents_allow_access(1, &gpu, nullptr, kern_args);
  if (err != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "CHILD: cannot grant GPU access to kernargs (%d)\n", err);
    return kChildExitFail;
  }
  memset(kern_args, 0, kernarg_bytes);
  reinterpret_cast<void**>(kern_args)[fault_case.num_pointer_args - 1] = out_buffer;

  hsa_signal_t signal;
  err = hsa_signal_create(1, 0, nullptr, &signal);
  if (err != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "CHILD: hsa_signal_create failed (%d)\n", err);
    return kChildExitFail;
  }

  hsa_kernel_dispatch_packet_t aql;
  memset(&aql, 0, sizeof(aql));
  aql.setup = 1;
  aql.workgroup_size_x = kNumWorkItems;
  aql.workgroup_size_y = 1;
  aql.workgroup_size_z = 1;
  aql.grid_size_x = kNumWorkItems;
  aql.grid_size_y = 1;
  aql.grid_size_z = 1;
  // Declare the kernel's real scratch/LDS sizes. On-demand scratch
  // allocation only finds queued packets that declare private_segment_size
  // greater than zero; a kernel that needs scratch dispatched with zero
  // here leaves the allocator's packet search empty.
  aql.private_segment_size = private_segment_size();
  aql.group_segment_size = group_segment_size();
  aql.kernel_object = kernel_object();
  aql.kernarg_address = kern_args;
  aql.completion_signal = signal;

  const uint32_t queue_mask = queue->size - 1;
  uint64_t index = hsa_queue_load_write_index_relaxed(queue);
  hsa_queue_store_write_index_relaxed(queue, index + 1);

  hsa_kernel_dispatch_packet_t* queue_packet =
      reinterpret_cast<hsa_kernel_dispatch_packet_t*>(queue->base_address) + (index & queue_mask);
  memcpy(reinterpret_cast<char*>(queue_packet) + 4, reinterpret_cast<char*>(&aql) + 4,
         sizeof(aql) - 4);

  uint32_t aql_header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  aql_header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
  aql_header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;
  __atomic_store_n(reinterpret_cast<uint32_t*>(queue_packet), aql_header | (aql.setup << 16),
                   __ATOMIC_RELEASE);

  hsa_signal_store_relaxed(queue->doorbell_signal, index);

  // Poll for the fault. The completion signal is deliberately not waited on:
  // the dispatch faults, so it is never satisfied.
  int waited_ms = 0;
  while (!g_fault.fired.load(std::memory_order_acquire) &&
         !g_queue_error.fired.load(std::memory_order_acquire) && waited_ms < kFaultWaitMs) {
    usleep(kChildPollMs * 1000);
    waited_ms += kChildPollMs;
  }

  if (g_queue_error.fired.load(std::memory_order_acquire)) {
    hsa_status_t seen = g_queue_error.status.load(std::memory_order_relaxed);
    hsa_status_t mem_fault = static_cast<hsa_status_t>(HSA_STATUS_ERROR_MEMORY_FAULT);
    hsa_status_t aperture_viol =
        static_cast<hsa_status_t>(HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION);
    fprintf(stdout, "CHILD: %s queue exception status=0x%x\n", gpu_name, seen);
    // A queue exception is a pass only where the case allows one, and only
    // for the two statuses a bad address can produce.
    if (!fault_case.accept_queue_exception) {
      fprintf(stderr, "CHILD: unexpected queue exception 0x%x on %s; this fault was expected as "
                      "a system event\n",
              seen, gpu_name);
      return kChildExitFail;
    }
    if (seen != mem_fault && seen != aperture_viol) {
      fprintf(stderr, "CHILD: queue exception 0x%x is neither a memory fault nor an "
                      "aperture violation on %s\n",
              seen, gpu_name);
      return kChildExitFail;
    }
    return kChildExitPass;
  }

  if (!g_fault.fired.load(std::memory_order_acquire)) {
    fprintf(stderr, "CHILD: no fault reported after %d ms on %s (neither a system event nor %s)\n",
            kFaultWaitMs, gpu_name,
            fault_case.accept_queue_exception ? "a queue exception" : "any queue error");
    return kChildExitFail;
  }

  int child_result = kChildExitPass;

  uint32_t seen_type = g_fault.event_type.load(std::memory_order_relaxed);
  if (seen_type != static_cast<uint32_t>(HSA_AMD_GPU_MEMORY_FAULT_EVENT)) {
    fprintf(stderr, "CHILD: expected HSA_AMD_GPU_MEMORY_FAULT_EVENT (%d), got %u on %s\n",
            HSA_AMD_GPU_MEMORY_FAULT_EVENT, seen_type, gpu_name);
    return kChildExitFail;
  }

  uint64_t seen_agent = g_fault.agent_handle.load(std::memory_order_relaxed);
  if (seen_agent != gpu.handle) {
    fprintf(stderr, "CHILD: fault reported on agent 0x%lx, dispatched to 0x%lx (%s)\n",
            static_cast<unsigned long>(seen_agent), static_cast<unsigned long>(gpu.handle),
            gpu_name);
    child_result = kChildExitFail;
  }

  uint64_t seen_va = g_fault.virtual_address.load(std::memory_order_relaxed);
  if (fault_case.require_first_page_va) {
    // The kernel reads ptr[gid] with ptr == nullptr and gid < 64, so the
    // faulting address is in the first page whether the runtime reports the
    // exact address or the page base.
    if (seen_va >= 4096) {
      fprintf(stderr, "CHILD: fault address 0x%lx is outside the first page on %s\n",
              static_cast<unsigned long>(seen_va), gpu_name);
      child_result = kChildExitFail;
    }
  }

  // The reason mask is reported, not asserted. Which bits KFD sets for a
  // given fault is not established by any source consulted here, and a real
  // gfx950 VM fault has been observed reporting no reason bits at all.
  uint32_t seen_mask = g_fault.fault_reason_mask.load(std::memory_order_relaxed);

  fprintf(stdout, "CHILD: %s fault va=0x%lx reason=0x%x\n", gpu_name,
          static_cast<unsigned long>(seen_va), seen_mask);

  // No teardown: the queues this process owns on the faulting GPU have been
  // evicted, so hsa_shut_down() has nothing valid to release. Leave it to
  // process exit.
  return child_result;
}

// Polls waitpid(WNOHANG) for up to timeout_ms. Returns the reaped pid, 0 on
// timeout, or -1 on a waitpid() error other than EINTR.
static pid_t WaitForChildExit(pid_t child, int timeout_ms, int* status) {
  int elapsed_ms = 0;
  while (elapsed_ms < timeout_ms) {
    pid_t reaped = waitpid(child, status, WNOHANG);
    if (reaped == child) return reaped;
    if (reaped < 0 && errno != EINTR) return -1;
    usleep(kChildPollMs * 1000);
    elapsed_ms += kChildPollMs;
  }
  return 0;
}

int TrapHandlerFaultTest::ReapChild(pid_t child, size_t gpu_index) {
  int status = 0;
  pid_t reaped = WaitForChildExit(child, kChildTimeoutMs, &status);

  if (reaped < 0) {
    ADD_FAILURE() << "waitpid() failed: " << strerror(errno);
    return -1;
  }

  if (reaped != child) {
    kill(child, SIGKILL);
    reaped = WaitForChildExit(child, kChildKillGraceMs, &status);
    if (reaped != child) {
      ADD_FAILURE() << "Child for GPU " << gpu_index << " did not exit within "
                    << kChildKillGraceMs << " ms of SIGKILL after a " << kChildTimeoutMs
                    << " ms timeout; it is likely wedged in the kernel driver and the "
                       "device may need a reset";
      return -1;
    }
    ADD_FAILURE() << "Child for GPU " << gpu_index << " timed out after " << kChildTimeoutMs
                  << " ms waiting for the memory fault event";
    return -1;
  }

  if (WIFEXITED(status)) return WEXITSTATUS(status);

  if (WIFSIGNALED(status)) {
    int sig = WTERMSIG(status);
    // SIGABRT here means the runtime took the std::abort() path in
    // runtime.cpp, i.e. the registered handler did not suppress it.
    ADD_FAILURE() << "Child for GPU " << gpu_index << " died on signal " << sig << " ("
                  << strsignal(sig) << ")"
                  << (sig == SIGABRT ? "; the system event handler did not suppress the "
                                       "unhandled-VM-fault abort"
                                     : "");
    return -1;
  }

  ADD_FAILURE() << "Child for GPU " << gpu_index << " neither exited nor was signalled (raw status="
                << status << ")";
  return -1;
}

void TrapHandlerFaultTest::RunFaultCaseOnAllGPUs(const FaultCase& fault_case,
                                                 const char* failure_message) {
  gpus_tested_ = 0;
  bool recorded_failure = false;

  // Walk GPU indices until a child reports there is no GPU at that index.
  // The parent must not call hsa_init() to count them.
  for (size_t gpu_index = 0;; ++gpu_index) {
    pid_t child = RunFaultingDispatchInChild(gpu_index, fault_case);
    ASSERT_GT(child, 0) << "fork() failed: " << strerror(errno);

    int code = ReapChild(child, gpu_index);
    if (code == kChildExitNoSuchGpu) break;
    if (code < 0) {
      recorded_failure = true;
      break;  // failure already recorded; do not fault more GPUs
    }

    if (code == kChildExitSkip) {
      std::cout << "[ SKIPPED ] GPU " << gpu_index << ": runtime precondition not met"
                << std::endl;
      continue;
    }

    ++gpus_tested_;
    EXPECT_EQ(kChildExitPass, code) << failure_message << " on GPU " << gpu_index;
    // A child that failed for a reason independent of the GPU index would fail
    // the same way at every index. Stop at the first failure rather than fault
    // the remaining GPUs for no extra information.
    if (code != kChildExitPass) {
      recorded_failure = true;
      break;
    }
  }

  // Only a run that tested nothing and failed nothing is a skip. Recording a
  // skip after ADD_FAILURE would report the same test as both.
  if (gpus_tested_ == 0 && !recorded_failure) {
    const ::testing::TestInfo* info = ::testing::UnitTest::GetInstance()->current_test_info();
    std::string testName = std::string(info->test_case_name()) + "." + info->name();
    std::string reason = "no GPU was available to fault";
    std::cout << "[ SKIPPED ] " << reason << std::endl;
    rocrtst::SkippedTestTracker::getInstance().recordSkip(testName, reason);
  }
}

void TrapHandlerFaultTest::TestMemoryViolationReportsFaultEvent(void) {
  if (test_skipped_) return;

#ifdef ROCRTST_ASAN
  // fork() is unsupported under ASan.
  {
    const ::testing::TestInfo* info = ::testing::UnitTest::GetInstance()->current_test_info();
    std::string testName = std::string(info->test_case_name()) + "." + info->name();
    std::string reason = "fork() is unsupported under ASan";
    std::cout << "[ SKIPPED ] " << reason << std::endl;
    rocrtst::SkippedTestTracker::getInstance().recordSkip(testName, reason);
  }
  return;
#else
  const FaultCase fault_case = {"trap_memory_violation", 2 /* num_pointer_args */,
                                false /* accept_queue_exception */,
                                true /* require_first_page_va */};
  RunFaultCaseOnAllGPUs(fault_case, "Memory violation was not reported as a system fault event");
#endif
}

void TrapHandlerFaultTest::TestApertureViolationFaults(void) {
  if (test_skipped_) return;

#ifdef ROCRTST_ASAN
  // fork() is unsupported under ASan.
  {
    const ::testing::TestInfo* info = ::testing::UnitTest::GetInstance()->current_test_info();
    std::string testName = std::string(info->test_case_name()) + "." + info->name();
    std::string reason = "fork() is unsupported under ASan";
    std::cout << "[ SKIPPED ] " << reason << std::endl;
    rocrtst::SkippedTestTracker::getInstance().recordSkip(testName, reason);
  }
  return;
#else
  const FaultCase fault_case = {"trap_aperture_violation", 1 /* num_pointer_args */,
                                true /* accept_queue_exception */,
                                false /* require_first_page_va */};
  RunFaultCaseOnAllGPUs(fault_case,
                        "Aperture-hole access produced neither a memory fault event nor a "
                        "queue exception");
#endif
}
