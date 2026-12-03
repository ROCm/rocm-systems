/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef ROCRTST_SUITES_FUNCTIONAL_TRAP_HANDLER_FAULT_TEST_H_
#define ROCRTST_SUITES_FUNCTIONAL_TRAP_HANDLER_FAULT_TEST_H_

#include <sys/types.h>

#include "common/base_rocr.h"
#include "suites/test_common/test_base.h"

// Trap handler coverage for the faults that may not be observable through the
// queue error callback, and that are therefore not testable from the
// TrapHandlerTest class.
//
// Two runtime behaviours drive the shape of this test:
//
//   1. A GPU VM fault never reaches the queue error callback. The exception
//      path in core/runtime/amd_aql_queue.cpp returns as soon as it has
//      marked the queue faulted and signalled the fault, before the
//      errors_callback_ invocation further down. A test that waits on that
//      callback therefore waits for something that cannot happen.
//
//   2. With no system event handler registered, core/runtime/runtime.cpp
//      calls std::abort() on an unhandled VM fault. That block is outside
//      the enclosing #ifndef NDEBUG region, so it aborts in Release as well
//      as Debug. Registering a handler that returns HSA_STATUS_SUCCESS is
//      what suppresses it.
//
// So the fault is observed through hsa_amd_register_system_event_handler,
// and - for the cases that may instead raise a queue exception - through a
// queue error callback registered alongside it.
//
// The dispatch runs in a forked child because a VM fault is not recoverable
// in-process: KFD evicts every queue the process owns on that GPU
// (kfd_debug.c calls kfd_evict_process_device for EC_DEVICE_MEMORY_VIOLATION).
// The fork happens before hsa_init so that the parent never maps GPU memory;
// see device_mem_no_host_access.cc for why a post-init fork is unsafe.
class TrapHandlerFaultTest : public TestBase {
 public:
  TrapHandlerFaultTest(void);
  virtual ~TrapHandlerFaultTest(void);

  // SetUp/Run/Close are overridden to keep the parent free of HSA state;
  // the runtime is only initialized inside the forked child.
  virtual void SetUp(void);
  virtual void Run(void);
  virtual void Close(void);
  virtual void DisplayTestInfo(void);
  virtual void DisplayResults(void) const;

  // Dispatches a kernel that dereferences a null pointer on each GPU in
  // turn and verifies the resulting HSA_AMD_GPU_MEMORY_FAULT_EVENT.
  void TestMemoryViolationReportsFaultEvent(void);

  // Dispatches a kernel that accesses an address in the aperture "hole" on
  // each GPU in turn. Either outcome is accepted: a memory fault event, or a
  // queue error callback reporting an aperture violation. Which one the
  // hardware produces depends on whether the access is caught by the hole
  // check (MEMVIOL) or by address translation (XNACK_ERROR), and the
  // shader programming guide documents both for a hole access.
  void TestApertureViolationFaults(void);

 private:
  // Which kernel the child dispatches and what it is allowed to observe.
  struct FaultCase {
    const char* kernel_name;
    // Number of pointer-sized kernel arguments. The output buffer is always
    // the last one; any argument before it is left null, which is what makes
    // trap_memory_violation fault.
    int num_pointer_args;
    // When true, a queue error callback reporting a memory fault or an
    // aperture violation is accepted in place of a system fault event.
    bool accept_queue_exception;
    // When true, the fault address must land in the first page. Only
    // meaningful for the null-dereference case.
    bool require_first_page_va;
  };

  // Runs the faulting dispatch on the GPU at gpu_index inside a forked
  // child. Returns the child PID, or -1 on fork() failure. The caller must
  // waitpid() the returned PID.
  pid_t RunFaultingDispatchInChild(size_t gpu_index, const FaultCase& fault_case);

  // The child half of RunFaultingDispatchInChild. Returns the exit code the
  // child should use. Split out so that the fork wrapper can catch any C++
  // exception thrown by the rocrtst helpers before it escapes into gtest.
  int ChildBody(size_t gpu_index, const FaultCase& fault_case);

  // Waits for one child and reports its outcome. Returns the child exit
  // code, or -1 if the child did not exit normally (the failure is already
  // recorded on the gtest when that happens).
  int ReapChild(pid_t child, size_t gpu_index);

  // Walks every GPU index, running fault_case in a child on each.
  void RunFaultCaseOnAllGPUs(const FaultCase& fault_case, const char* failure_message);

  int gpus_tested_{0};
};

#endif  // ROCRTST_SUITES_FUNCTIONAL_TRAP_HANDLER_FAULT_TEST_H_
