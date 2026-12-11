/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef ROCRTST_SUITES_NEGATIVE_SIGNAL_EXHAUSTION_ERROR_HANDLER_H_
#define ROCRTST_SUITES_NEGATIVE_SIGNAL_EXHAUSTION_ERROR_HANDLER_H_

#include <sys/types.h>

#include <atomic>
#include <cstdint>

#include "common/base_rocr.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"
#include "suites/test_common/test_base.h"

// Verifies that GPU exceptions reported by KFD are still delivered to the system event handler
// after the process has used up all of its KFD events.
//
// KFD evicts every queue a process has on a device when it takes a GPU page fault and never
// restores them, so any later GPU work in that process hangs. All HSA work for this test therefore
// runs in a forked child and the parent (the gtest process) never calls hsa_init().
class SignalExhaustionErrorHandlerTest : public TestBase {
 public:
  SignalExhaustionErrorHandlerTest();

  // @Brief: Destructor for the SignalExhaustionErrorHandlerTest class
  virtual ~SignalExhaustionErrorHandlerTest();

  // @Brief: Setup the environment for measurement. Does not call hsa_init(): the runtime is only
  // initialized in the forked child.
  virtual void SetUp();

  // @Brief: Nothing to do, the work is done in the forked child
  virtual void Run();

  // @Brief: Nothing to clean up in the parent, the child tears down its own runtime
  virtual void Close();

  // @Brief: Display results
  virtual void DisplayResults() const;

  // @Brief: Display information about what this test does
  virtual void DisplayTestInfo(void);

  // @Brief: Allocate more signals than KFD has events, subscribe to the system
  // event handler, submit an invalid AQL dispatch packet and verify that the
  // resulting exception is reported to the system event handler.
  void TestSystemErrorHandlerAfterSignalExhaustion(void);

 private:
  // State shared with the system event handler. It is a member (not a local) because the handler
  // stays registered until hsa_shut_down() and is called one last time with the shutdown event.
  struct CallbackData {
    std::atomic<bool> fault_reported{false};
    std::atomic<uint64_t> fault_address{0};
    std::atomic<uint64_t> fault_agent{0};
  };

  static hsa_status_t SystemEventCallback(const hsa_amd_event_t* event, void* data);

  // Runs in the forked child: initializes HSA, runs the test body and shuts HSA down.
  // Returns true when no gtest assertion failed.
  bool RunInChild(void);

  void RunOnAgent(hsa_agent_t gpu_agent);

  CallbackData cb_data_;
  bool system_handler_registered_;
};

#endif  // ROCRTST_SUITES_NEGATIVE_SIGNAL_EXHAUSTION_ERROR_HANDLER_H_
