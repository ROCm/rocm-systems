/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef ROCRTST_SUITES_FUNCTIONAL_IPC_EXTENDED_H_
#define ROCRTST_SUITES_FUNCTIONAL_IPC_EXTENDED_H_

#include <sys/types.h>
#include <unistd.h>
#include <atomic>

#include "common/base_rocr.h"
#include "hsa/hsa.h"
#include "suites/test_common/test_base.h"

/**
 * Extended IPC shared memory structure for complex test scenarios
 */
struct IPCExtendedShared {
  std::atomic<int> token;
  std::atomic<int> count;
  std::atomic<size_t> size;
  std::atomic<int> child_status;
  std::atomic<int> parent_status;
  std::atomic<int> phase;  // Multi-phase sync
  hsa_amd_ipc_memory_t handle;
  hsa_amd_ipc_memory_t handle2;  // Second handle for re-export tests
  hsa_amd_ipc_signal_t signal_handle;
};

/**
 * IPCExtendedTestBase - Common parent/child fork scaffolding shared by the
 * extended IPC tests below.
 *
 * Every derived test maps an IPCExtendedShared segment, forks a child, and
 * runs the same token handshake before HSA is initialized, then splits into a
 * parent and a child scenario. Only those two scenario bodies differ, so the
 * whole harness - SetUp(), Run(), Close(), the display hooks and the verbose
 * banner - is implemented once here. A derived test supplies nothing but
 * ParentProcessImpl() and ChildProcessImpl().
 */
class IPCExtendedTestBase : public TestBase {
 public:
  virtual void SetUp();
  virtual void Run();
  virtual void Close();
  virtual void DisplayResults() const;
  virtual void DisplayTestInfo(void);

 protected:
  // Maps the IPCExtendedShared segment, clears it, forks a child process, and
  // runs the initial token handshake. Sets parentProcess_, child_ and shared_
  // in both processes. Uses ASSERT_* internally, so callers must check
  // ::testing::Test::HasFatalFailure() before continuing.
  void ForkWithHandshake();

  uint32_t RealIterationNum(void);
  void PrintVerboseMesg(void);

  // The scenario halves. Run() dispatches to one of these according to which
  // side of the fork it is on.
  virtual void ParentProcessImpl() = 0;
  virtual void ChildProcessImpl() = 0;

  int child_;
  IPCExtendedShared* shared_;
  bool parentProcess_;
  // Set once the fork has happened, so a failure can tell the two processes
  // apart. parentProcess_ is meaningless before that point.
  bool forked_ = false;
  size_t gpu_mem_granule;
  int32_t timeout_ = 0x20000;
};

/**
 * IPCServerRestartTest - Tests socket-server restart race condition
 *
 * Scenario: When all exports are freed while the old server thread is still
 * blocked in accept(), and a new export comes in, the server needs to restart.
 *
 * Test flow:
 * 1. Parent: Export memory buffer A -> starts IPC socket server
 * 2. Child: Attach to buffer A
 * 3. Child: Detach from buffer A
 * 4. Parent: Free buffer A -> ipc_sock_server_conns_ becomes empty
 * 5. Parent: Export new buffer B -> triggers server restart logic
 * 6. Child: Attach to buffer B -> validates restart succeeded
 * 7. Both: Cleanup
 */
class IPCServerRestartTest : public IPCExtendedTestBase {
 public:
  IPCServerRestartTest();
  virtual ~IPCServerRestartTest();

 private:
  void ParentProcessImpl();
  void ChildProcessImpl();
};

/**
 * IPCFreeBeforeDetachTest - Tests free-before-detach bookkeeping
 *
 * Scenario: Exporter frees memory while importer hasn't detached yet.
 * Tests that:
 * 1. FreeMemory correctly removes ipc_sock_server_conns_ entry
 * 2. No stale connection entries remain
 * 3. Subsequent export still succeeds
 *
 * Test flow:
 * 1. Parent: Export memory buffer
 * 2. Child: Attach to buffer
 * 3. Parent: Free the buffer (before child detaches)
 * 4. Parent: Export a new buffer (should succeed, no stale entries)
 * 5. Child: Detach from old buffer
 * 6. Child: Attach to new buffer and verify its distinct pattern (validates
 *    cleanup worked and that the child sees buffer 2, not stale buffer 1 data)
 * 7. Both: Normal cleanup
 */
class IPCFreeBeforeDetachTest : public IPCExtendedTestBase {
 public:
  IPCFreeBeforeDetachTest();
  virtual ~IPCFreeBeforeDetachTest();

 private:
  void ParentProcessImpl();
  void ChildProcessImpl();
};

/**
 * IPCRepeatedHandleTest - Tests repeated IPC handle creation
 *
 * Scenario: Create multiple IPC handles for the same or different memory
 * regions across several allocate/export/attach/detach/free cycles, including
 * a duplicate export of the same buffer and a double attach/detach of the
 * same handle. Every call is asserted to return HSA_STATUS_SUCCESS, so this
 * catches a cycle that starts failing outright (for example a stale
 * bookkeeping entry rejecting a later export or attach). It does not sample
 * any handle, fd or memory count, so it cannot detect a leak that keeps
 * returning HSA_STATUS_SUCCESS - it is not a leak-detection test.
 *
 * Test flow:
 * 1. Parent: Allocate buffer, create IPC handle
 * 2. Parent: Create IPC handle again for same buffer
 * 3. Child: Attach/detach multiple times
 * 4. Parent: Free and re-allocate
 * 5. Repeat cycle to catch a cycle that fails outright
 */
class IPCRepeatedHandleTest : public IPCExtendedTestBase {
 public:
  IPCRepeatedHandleTest();
  virtual ~IPCRepeatedHandleTest();

 private:
  void ParentProcessImpl();
  void ChildProcessImpl();

  static constexpr int kRepeatCount = 3;
};

#endif  // ROCRTST_SUITES_FUNCTIONAL_IPC_EXTENDED_H_
