/*
 * =============================================================================
 *   ROC Runtime Conformance Release License
 * =============================================================================
 * The University of Illinois/NCSA
 * Open Source License (NCSA)
 *
 * Copyright (c) 2017, Advanced Micro Devices, Inc.
 * All rights reserved.
 *
 * Developed by:
 *
 *                 AMD Research and AMD ROC Software Development
 *
 *                 Advanced Micro Devices, Inc.
 *
 *                 www.amd.com
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal with the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 *  - Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimers.
 *  - Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimers in
 *    the documentation and/or other materials provided with the distribution.
 *  - Neither the names of <Name of Development Group, Name of Institution>,
 *    nor the names of its contributors may be used to endorse or promote
 *    products derived from this Software without specific prior written
 *    permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS WITH THE SOFTWARE.
 *
 */

#include <string>
#include <vector>
#include <memory>

#include "gtest/gtest.h"
#include "suites/functional/agent_props.h"
#include "suites/functional/debug_basic.h"
#include "suites/functional/memory_basic.h"
#include "suites/functional/memory_access.h"
#include "suites/functional/ipc.h"
#include "suites/functional/ipc_extended.h"
#include "suites/functional/memory_alignment.h"
#include "suites/functional/memory_atomics.h"
#include "suites/functional/memory_allocation.h"
#include "suites/functional/memory_fragment.h"
#include "suites/functional/device_mem_no_host_access.h"
#include "suites/functional/memory_fill.h"
#include "suites/functional/memory_copy_engine.h"
#include "suites/functional/batch_copy_dep_signal_limit_test.h"
#include "suites/functional/concurrent_first_copy.h"
#include "suites/functional/head_of_line_blocking_test.h"
#include "suites/functional/scratch_memory.h"
#include "suites/functional/deallocation_notifier.h"
#include "suites/functional/self_modifying_code.h"
#include "suites/functional/virtual_memory.h"
#include "suites/functional/loader_reserved_address.h"
#include "suites/functional/svm_memory.h"
#include "suites/functional/time_stamp.h"
#include "suites/functional/heap_reservation.h"
#include "suites/performance/dispatch_time.h"
#include "suites/performance/memory_async_copy.h"
#if ENABLE_COPY_NUMA
#include "suites/performance/memory_async_copy_numa.h"
#endif
#include "suites/performance/memory_async_copy_on_engine.h"
#include "suites/performance/enqueueLatency.h"
#include "suites/performance/agent_preload.h"
#include "suites/performance/signal_hint_cost.h"
#include "suites/negative/memory_allocate_negative_tests.h"
#include "suites/negative/queue_validation.h"
#include "suites/stress/memory_concurrent_tests.h"
#include "suites/stress/queue_write_index_concurrent_tests.h"
#include "suites/test_common/test_case_template.h"
#include "suites/functional/test_fault_example.h"
#include "suites/test_common/main.h"
#include "suites/test_common/test_common.h"
#include "suites/functional/concurrent_init.h"
#include "suites/functional/concurrent_init_shutdown.h"
#include "suites/functional/concurrent_shutdown.h"
#include "suites/functional/concurrent_async_copy.h"
#include "suites/functional/reference_count.h"
#include "suites/functional/pc_sampling_extension_table_test.h"
#include "suites/functional/signal_concurrent.h"
#include "suites/functional/signal_allocation_validation.h"
#include "suites/functional/signal_wait_multi.h"
#include "suites/functional/signal_yielding_poll.h"
#include "suites/functional/metadata_prefetch.h"
#include "suites/functional/metadata_optional_fields.h"
#include "suites/functional/aql_barrier_bit.h"
#include "suites/functional/signal_kernel.h"
#include "suites/functional/cu_masking.h"
#include "suites/functional/filter_devices.h"
#include "suites/functional/fp_exception_shutdown.h"
#include "suites/functional/gpu_coredump.h"
#include "suites/functional/gpu_discovery_deprecated.h"
#include "suites/functional/gl2_cache_test.h"
#include "suites/functional/signal_batch_test.h"
#include "suites/functional/signal_hints.h"
#include "amd_smi/amdsmi.h"
#include "common/common.h"
#include "suites/functional/counted_queues.h"
#include "suites/functional/queue_create.h"
#include "suites/functional/cuid.h"
#include "suites/functional/pc_sampling_test.h"
#include "suites/functional/trap_handler_fault_test.h"
#include "suites/functional/trap_handler_test.h"
#include "common/os.h"
#include "common/platform_filter.h"
#include "common/base_rocr_utils.h"
#include "common/env_config.h"

static RocrTstGlobals *sRocrtstGlvalues = nullptr;

static void SetFlags(TestBase *test) {
  assert(sRocrtstGlvalues != nullptr);

  test->set_num_iteration(sRocrtstGlvalues->num_iterations);
  test->set_verbosity(sRocrtstGlvalues->verbosity);
  test->set_monitor_verbosity(sRocrtstGlvalues->monitor_verbosity);
}

static bool RunCustomTestProlog(TestBase *test) {
  SetFlags(test);

  test->DisplayTestInfo();
  test->SetUp();
  if (test->isTestSkipped()) {
    return false;  // Test was skipped, don't run test method
  }
  test->Run();
  return true;  // Test ran successfully, OK to run test method
}
static void RunCustomTestEpilog(TestBase *test) {
  test->DisplayResults();
  test->Close();
  return;
}

// If the test case one big test, you should use RunGenericTest()
// to run the test case. OTOH, if the test case consists of multiple
// functions to be run as separate tests, follow this pattern:
//   * RunCustomTestProlog(test)  // Run() should contain minimal code
//   * <insert call to actual test function within test case>
//   * RunCustomTestEpilog(test)
static void RunGenericTest(TestBase *test) {
  if (!RunCustomTestProlog(test)) {
    return;  // Test was skipped, don't run epilog
  }
  RunCustomTestEpilog(test);
  return;
}

// TEST ENTRY TEMPLATE:
// TEST(rocrtst, Perf_<test name>) {
//  <Test Implementation class> <test_obj>;
//
//  // Copy and modify implementation of RunGenericTest() if you need to deviate
//  // from the standard pattern implemented there.
//  RunGenericTest(&<test_obj>);
// }

TEST(rocrtst, Test_Example) {
  TestExample tst;

  RunGenericTest(&tst);
}

TEST(rocrtst, Test_Example_InterruptDisabled) {
  TestExample tst;
  rocrtst::SetEnv("HSA_ENABLE_INTERRUPT", "0");
  RunGenericTest(&tst);
}

TEST(rocrtst, Test_MetadataPrefetchPacket) {
  MetadataPrefetch tst;

  RunGenericTest(&tst);
}

TEST(rocrtstFunc, Metadata_Optional_Dispatch_Baseline) {
    MetadataOptionalFields tst;
    if (!RunCustomTestProlog(&tst)) return;
    tst.DispatchWithEmptyField(MetadataOptionalFields::EmptyField::kNone);
    RunCustomTestEpilog(&tst);
}

TEST(rocrtstFunc, Metadata_Optional_Dispatch_Empty_EventId) {
    MetadataOptionalFields tst;
    if (!RunCustomTestProlog(&tst)) return;
    tst.DispatchWithEmptyField(MetadataOptionalFields::EmptyField::kEventId);
    RunCustomTestEpilog(&tst);
}

TEST(rocrtstFunc, Metadata_Optional_Barrier_Baseline) {
    MetadataOptionalFields tst;
    if (!RunCustomTestProlog(&tst)) return;
    tst.BarrierWithEmptyField(MetadataOptionalFields::EmptyField::kNone);
    RunCustomTestEpilog(&tst);
}

TEST(rocrtstFunc, Metadata_Optional_Barrier_Empty_EventId) {
    MetadataOptionalFields tst;
    if (!RunCustomTestProlog(&tst)) return;
    tst.BarrierWithEmptyField(MetadataOptionalFields::EmptyField::kEventId);
    RunCustomTestEpilog(&tst);
}

TEST(rocrtstFunc, MemoryAccessTests) {
  MemoryAccessTest mt;
  if (!RunCustomTestProlog(&mt)) return;
  mt.CPUAccessToGPUMemoryTest();
  mt.GPUAccessToCPUMemoryTest();
  RunCustomTestEpilog(&mt);
}

TEST(rocrtstFunc, MemoryAccessCoherent) {
  MemoryAccessTest mt;
  if (!RunCustomTestProlog(&mt)) return;
  mt.MemoryAccessCoherentTest();
  RunCustomTestEpilog(&mt);
}

TEST(rocrtstFunc, GroupMemoryAllocationTest) {
  MemoryAllocationTest ma(true, false);
  if (!RunCustomTestProlog(&ma)) return;
  ma.GroupMemoryDynamicAllocation();
  RunCustomTestEpilog(&ma);
}

TEST(rocrtstFunc, MemoryAllocateAndFreeTest) {
  MemoryAllocationTest ma(false, true);
  if (!RunCustomTestProlog(&ma)) return;
  ma.MemoryBasicAllocationAndFree();
  RunCustomTestEpilog(&ma);
}

TEST(rocrtstFunc, MemoryAllocateContiguousTest) {
  MemoryAllocationTest ma(false, true);
  if (!RunCustomTestProlog(&ma)) return;
  ma.MemoryAllocateContiguousTest();
  RunCustomTestEpilog(&ma);
}

TEST(rocrtstFunc, MemoryFill_Long_Dependency_Copy) {
  MemoryFill mf;

  if (!RunCustomTestProlog(&mf)) return;
  mf.LongDependencyCopyTest();
  RunCustomTestEpilog(&mf);
}

TEST(rocrtstFunc, MemoryFillTest) {
  MemoryFill mf;
  if (!RunCustomTestProlog(&mf)) return;
  mf.MemoryFillTest();
  RunCustomTestEpilog(&mf);
}

TEST(rocrtstFunc, Concurrent_Init_Test) {
  ConcurrentInitTest ci;
  if (!RunCustomTestProlog(&ci)) return;
  ci.TestConcurrentInit();
  RunCustomTestEpilog(&ci);
}

TEST(rocrtstFunc, Concurrent_Init_Shutdown_Test) {
  ConcurrentInitShutdownTest ci;
  if (!RunCustomTestProlog(&ci)) return;
  ci.TestConcurrentInitShutdown();
  RunCustomTestEpilog(&ci);
}
TEST(rocrtstFunc, Concurrent_Shutdown) {
  ConcurrentShutdownTest cs;
  if (!RunCustomTestProlog(&cs)) return;
  cs.TestConcurrentShutdown();
  RunCustomTestEpilog(&cs);
}

TEST(rocrtstFunc, SDMA_Doorbell_Race) {
  ConcurrentAsyncCopy sdr;
  if (!RunCustomTestProlog(&sdr)) return;
  sdr.TestSdmaDoorbellRace();
  RunCustomTestEpilog(&sdr);
}

TEST(rocrtstFunc, SDMA_Engine_Exhaustion) {
  ConcurrentAsyncCopy see;
  if (!RunCustomTestProlog(&see)) return;
  see.TestSdmaEngineExhaustion();
  RunCustomTestEpilog(&see);
}

TEST(rocrtstFunc, Concurrent_Copy_Signal_Completion_Race) {
  ConcurrentAsyncCopy scr;
  if (!RunCustomTestProlog(&scr)) return;
  scr.TestSignalCompletionRace();
  RunCustomTestEpilog(&scr);
}

TEST(rocrtstFunc, Concurrent_Copy_Size_Stress) {
  ConcurrentAsyncCopy vcss;
  if (!RunCustomTestProlog(&vcss)) return;
  vcss.TestVaryingCopySizeStress();
  RunCustomTestEpilog(&vcss);
}

TEST(rocrtstFunc, Concurrent_Copy_And_Kernel_Dispatch) {
  ConcurrentAsyncCopy cckd;
  if (!RunCustomTestProlog(&cckd)) return;
  cckd.TestConcurrentCopyAndKernelDispatch();
  RunCustomTestEpilog(&cckd);
}

TEST(rocrtstFunc, Basic_Memory_Copy_Test) {
  ConcurrentAsyncCopy bmc;
  if (!RunCustomTestProlog(&bmc)) return;
  bmc.TestBasicMemoryCopy();
  RunCustomTestEpilog(&bmc);
}

TEST(rocrtstStress, Multithreaded_Memory_Copy_Test) {
  ConcurrentAsyncCopy mmc;
  if (!RunCustomTestProlog(&mmc)) return;
  mmc.TestMultithreadedMemoryCopy();
  RunCustomTestEpilog(&mmc);
}

TEST(rocrtstFunc, Reference_Count) {
  ReferenceCountTest rc(true, false);
  if (!RunCustomTestProlog(&rc)) return;
  rc.TestReferenceCount();
  RunCustomTestEpilog(&rc);
}

TEST(rocrtstFunc, PcSamplingExtensionTable) {
  PcSamplingExtensionTableTest test;
  RunGenericTest(&test);
}

TEST(rocrtstFunc, Max_Reference_Count) {
  ReferenceCountTest rc(false, true);
  if (!RunCustomTestProlog(&rc)) return;
  rc.TestMaxReferenceCount();
  RunCustomTestEpilog(&rc);
}

TEST(rocrtstFunc, Signal_Destroy_Concurrently) {
  SignalConcurrentTest sd(true, false, false, false);
  if (!RunCustomTestProlog(&sd)) return;
  sd.TestSignalDestroyConcurrent();
  RunCustomTestEpilog(&sd);
}

TEST(rocrtstFunc, Signal_Max_Consumer) {
  SignalConcurrentTest sd(false, true, false, false);
  if (!RunCustomTestProlog(&sd)) return;
  sd.TestSignalCreateMaxConsumers();
  RunCustomTestEpilog(&sd);
}

TEST(rocrtstFunc, Signal_Create_Concurrently) {
  SignalConcurrentTest sd(false, false, false, true);
  if (!RunCustomTestProlog(&sd)) return;
  sd.TestSignalCreateConcurrent();
  RunCustomTestEpilog(&sd);
}

TEST(rocrtstFunc, Signal_Allocation_Validation) {
  SignalAllocationValidationTest sav;
  RunCustomTestProlog(&sav);
  sav.TestSignalAllocationValidation();
  RunCustomTestEpilog(&sav);
}

TEST(rocrtstFunc, Signal_Wait_Any_Nonzero_Index) {
  SignalWaitMultiTest swm;
  if (!RunCustomTestProlog(&swm)) return;
  swm.TestWaitAnyNonzeroSatisfyingIndex();
  RunCustomTestEpilog(&swm);
}

TEST(rocrtstFunc, Signal_Wait_Any_Compacted_Conds_Values) {
  SignalWaitMultiTest swm;
  if (!RunCustomTestProlog(&swm)) return;
  swm.TestWaitAnyCompactsConditionsAndValues();
  RunCustomTestEpilog(&swm);
}

TEST(rocrtstFunc, Signal_Wait_All_Satisfying_Values) {
  SignalWaitMultiTest swm;
  if (!RunCustomTestProlog(&swm)) return;
  swm.TestWaitAllReportsSatisfyingValues();
  RunCustomTestEpilog(&swm);
}

TEST(rocrtstFunc, Signal_Yielding_Poll_Long_Wait_Yields_Cpu) {
  SignalYieldingPollTest syp(true);
  if (!RunCustomTestProlog(&syp)) return;
  syp.TestLongWaitYieldsCpu();
  RunCustomTestEpilog(&syp);
}

TEST(rocrtstFunc, Signal_Yielding_Poll_Nap_Honors_Timeout) {
  SignalYieldingPollTest syp(true);
  if (!RunCustomTestProlog(&syp)) return;
  syp.TestNapHonorsTimeout();
  RunCustomTestEpilog(&syp);
}

TEST(rocrtstFunc, Signal_Yielding_Poll_Completion_During_Nap) {
  SignalYieldingPollTest syp(true);
  if (!RunCustomTestProlog(&syp)) return;
  syp.TestCompletionDuringNap();
  RunCustomTestEpilog(&syp);
}

TEST(rocrtstFunc, Signal_Yielding_Poll_Active_Hint_Widens_Hot_Window) {
  SignalYieldingPollTest syp(true);
  if (!RunCustomTestProlog(&syp)) return;
  syp.TestActiveHintWidensHotWindow();
  RunCustomTestEpilog(&syp);
}

TEST(rocrtstFunc, Signal_Busy_Wait_Default_Keeps_Spinning) {
  SignalYieldingPollTest syp(false);
  if (!RunCustomTestProlog(&syp)) return;
  syp.TestDefaultKeepsSpinning();
  RunCustomTestEpilog(&syp);
}

/* Disabled: GFX11+ HW_ID register layout for CU identification is uncertain */
TEST(rocrtstFunc, DISABLED_CU_Masking) {
  CU_Masking sd;
  RunGenericTest(&sd);
}

TEST(rocrtstFunc, IPC) {
    IPCTest ipc;
    RunGenericTest(&ipc);
}

TEST(rocrtstFunc, IPC_ServerRestart) {
  IPCServerRestartTest test;
  RunGenericTest(&test);
}

TEST(rocrtstFunc, IPC_FreeBeforeDetach) {
  IPCFreeBeforeDetachTest test;
  RunGenericTest(&test);
}

TEST(rocrtstFunc, IPC_RepeatedHandle) {
  IPCRepeatedHandleTest test;
  RunGenericTest(&test);
}

TEST(rocrtstFunc, Signal_Kernel_Set) {
    SignalKernelTest sk(SET);
    if (!RunCustomTestProlog(&sk)) return;
    sk.TestSignalKernelSet();
    RunCustomTestEpilog(&sk);
}

TEST(rocrtstFunc, Signal_Kernel_Multi_Set) {
    SignalKernelTest sk(MULTISET);
    if (!RunCustomTestProlog(&sk)) return;
    sk.TestSignalKernelMultiSet();
    RunCustomTestEpilog(&sk);
}

TEST(rocrtstFunc, Signal_Kernel_Wait) {
    SignalKernelTest sw(WAIT);
    if (!RunCustomTestProlog(&sw)) return;
    sw.TestSignalKernelWait();
    RunCustomTestEpilog(&sw);
}

TEST(rocrtstFunc, Signal_Kernel_Multi_Wait) {
    SignalKernelTest sw(MULTIWAIT);
    if (!RunCustomTestProlog(&sw)) return;
    sw.TestSignalKernelMultiWait();
    RunCustomTestEpilog(&sw);
}

TEST(rocrtstFunc, Aql_Barrier_Bit_Set) {
    AqlBarrierBitTest ab(true, false);
    if (!RunCustomTestProlog(&ab)) return;
    ab.BarrierBitSet();
    RunCustomTestEpilog(&ab);
}

TEST(rocrtstFunc, Aql_Barrier_Bit_Not_Set) {
    AqlBarrierBitTest ab(false, true);
    if (!RunCustomTestProlog(&ab)) return;
    ab.BarrierBitNotSet();
    RunCustomTestEpilog(&ab);
}

TEST(rocrtstFunc, Memory_Max_Mem) {
    MemoryTest mt;

    if (!RunCustomTestProlog(&mt)) return;
    mt.MaxSingleAllocationTest();
    RunCustomTestEpilog(&mt);
}

TEST(rocrtstFunc, Memory_Pointer_Info_UserData) {
    MemoryTest mt;

    if (!RunCustomTestProlog(&mt)) return;
    mt.PointerInfoUserDataTest();
    RunCustomTestEpilog(&mt);
}

TEST(rocrtstFunc, MemoryCopyEngine_Basic) {
    MemoryCopyEngineTest ce;
    if (!RunCustomTestProlog(&ce)) return;
    ce.CopyOnEngineTest();
    RunCustomTestEpilog(&ce);
}

TEST(rocrtstFunc, MemoryCopyEngine_Negative) {
    MemoryCopyEngineTest ce;
    if (!RunCustomTestProlog(&ce)) return;
    ce.CopyOnEngineNegativeTest();
    RunCustomTestEpilog(&ce);
}

TEST(rocrtstFunc, MemoryCopyEngine_Profiling) {
    MemoryCopyEngineTest ce;
    if (!RunCustomTestProlog(&ce)) return;
    ce.AsyncCopyProfilingTest();
    RunCustomTestEpilog(&ce);
}

TEST(rocrtstFunc, MemoryCopyEngine_Peer) {
    MemoryCopyEngineTest ce;
    if (!RunCustomTestProlog(&ce)) return;
    ce.PeerCopyTest();
    RunCustomTestEpilog(&ce);
}

TEST(rocrtstFunc, BatchCopyDepSignalLimit_ManyDepSignals) {
    BatchCopyDepSignalLimitTest dt;
    if (!RunCustomTestProlog(&dt)) return;
    dt.ManyDepSignalsTest();
    RunCustomTestEpilog(&dt);
}

TEST(rocrtstFunc, BatchCopyDepSignalLimit_ManyDepSignalsMultiEntry) {
    BatchCopyDepSignalLimitTest dt;
    if (!RunCustomTestProlog(&dt)) return;
    dt.ManyDepSignalsMultiEntryTest();
    RunCustomTestEpilog(&dt);
}

// Named in the MemoryCopyEngine_ family so that the tier lists and the platform block
// lists that match MemoryCopyEngine_* cover it.
TEST(rocrtstFunc, MemoryCopyEngine_Concurrent_First_D2H) {
    ConcurrentFirstCopyTest cf;
    if (!RunCustomTestProlog(&cf)) return;
    cf.TestConcurrentFirstDeviceToHostCopy();
    RunCustomTestEpilog(&cf);
}

TEST(rocrtstFunc, HeadOfLineBlocking_QueueFullBoundedWait) {
    RestoreEnvironmentVariable restore_sdma("HSA_ENABLE_SDMA");
    RestoreEnvironmentVariable restore_timeout("HSA_BLIT_RING_WAIT_TIMEOUT_MS");
    rocrtst::SetEnv("HSA_ENABLE_SDMA", "0");
    rocrtst::SetEnv("HSA_BLIT_RING_WAIT_TIMEOUT_MS", "5000");
    HeadOfLineBlockingTest ht;
    if (!RunCustomTestProlog(&ht)) return;
    ht.QueueFullBoundedWaitTest();
    RunCustomTestEpilog(&ht);
}

TEST(rocrtstFunc, HeadOfLineBlocking_DrainingRingDoesNotTimeOut) {
    RestoreEnvironmentVariable restore_sdma("HSA_ENABLE_SDMA");
    RestoreEnvironmentVariable restore_timeout("HSA_BLIT_RING_WAIT_TIMEOUT_MS");
    rocrtst::SetEnv("HSA_ENABLE_SDMA", "0");
    rocrtst::SetEnv("HSA_BLIT_RING_WAIT_TIMEOUT_MS", "3000");
    HeadOfLineBlockingTest ht;
    if (!RunCustomTestProlog(&ht)) return;
    ht.DrainingRingDoesNotTimeOutTest();
    RunCustomTestEpilog(&ht);
}

TEST(rocrtstFunc, HeadOfLineBlocking_LazyBlitInitNotBlockedByPendingDependency) {
    RestoreEnvironmentVariable restore_sdma("HSA_ENABLE_SDMA");
    RestoreEnvironmentVariable restore_force("HSA_FORCE_SDMA_SIZE");
    rocrtst::SetEnv("HSA_ENABLE_SDMA", "0");
    // A same-GPU copy below this size is routed to the device-to-host blit the test has
    // already built; 0 sends the probe to the device-to-device blit, which is built lazily.
    rocrtst::SetEnv("HSA_FORCE_SDMA_SIZE", "0");
    HeadOfLineBlockingTest ht;
    if (!RunCustomTestProlog(&ht)) return;
    ht.LazyBlitInitNotBlockedByPendingDependencyTest();
    RunCustomTestEpilog(&ht);
}

TEST(rocrtstFunc, HeadOfLineBlocking_AqlExtensionsQueryNotBlockedByPendingDependency) {
    RestoreEnvironmentVariable restore_sdma("HSA_ENABLE_SDMA");
    rocrtst::SetEnv("HSA_ENABLE_SDMA", "0");
    HeadOfLineBlockingTest ht;
    if (!RunCustomTestProlog(&ht)) return;
    ht.AqlExtensionsQueryNotBlockedByPendingDependencyTest();
    RunCustomTestEpilog(&ht);
}

TEST(rocrtstFunc, HeadOfLineBlocking_BatchCallNotFailedAfterPartialSubmission) {
    RestoreEnvironmentVariable restore_sdma("HSA_ENABLE_SDMA");
    RestoreEnvironmentVariable restore_timeout("HSA_BLIT_RING_WAIT_TIMEOUT_MS");
    RestoreEnvironmentVariable restore_force("HSA_FORCE_SDMA_SIZE");
    rocrtst::SetEnv("HSA_ENABLE_SDMA", "0");
    // Under the 3 s the test holds the ring, so a reservation that is bounded times out.
    rocrtst::SetEnv("HSA_BLIT_RING_WAIT_TIMEOUT_MS", "1000");
    // Keeps the gating same-GPU copy on the device-to-device blit the swap ops use.
    rocrtst::SetEnv("HSA_FORCE_SDMA_SIZE", "0");
    HeadOfLineBlockingTest ht;
    if (!RunCustomTestProlog(&ht)) return;
    ht.BatchCallNotFailedAfterPartialSubmissionTest();
    RunCustomTestEpilog(&ht);
}

TEST(rocrtstFunc, Scratch_Dynamic_Growth_Test) {
    ScratchMemoryTest sm;
    if (!RunCustomTestProlog(&sm)) return;
    sm.DynamicScratchGrowthTest();
    RunCustomTestEpilog(&sm);
}

TEST(rocrtstFunc, Scratch_Full_Device_And_Small_Grid_Test) {
    ScratchMemoryTest sm;
    if (!RunCustomTestProlog(&sm)) return;
    sm.ScratchFullDeviceAndSmallGridTest();
    RunCustomTestEpilog(&sm);
}

TEST(rocrtstFunc, Scratch_Queue_Create_Hint_Test) {
    ScratchMemoryTest sm;
    if (!RunCustomTestProlog(&sm)) return;
    sm.QueueCreateScratchHintTest();
    RunCustomTestEpilog(&sm);
}

TEST(rocrtstFunc, Scratch_Multi_Queue_Test) {
    ScratchMemoryTest sm;
    if (!RunCustomTestProlog(&sm)) return;
    sm.MultiQueueScratchTest();
    RunCustomTestEpilog(&sm);
}

TEST(rocrtstFunc, Scratch_Async_Limit_Test) {
    ScratchMemoryTest sm;
    if (!RunCustomTestProlog(&sm)) return;
    sm.AsyncScratchLimitTest();
    RunCustomTestEpilog(&sm);
}

TEST(rocrtstFunc, Memory_Available) {
    if (rocrtst::SkipOnWsl("MEMORY_AVAIL uses WDDM adapter-wide dynamic accounting on WSL/DXG")) return;
    MemoryTest mt;

    if (!RunCustomTestProlog(&mt)) return;
    mt.MemAvailableTest();
    RunCustomTestEpilog(&mt);
}

TEST(rocrtstFunc, Time_Stamp) {
  TimeStamp ts;
  if (!RunCustomTestProlog(&ts)) return;
  ts.TimeStampTest();
  RunCustomTestEpilog(&ts);
}

TEST(rocrtstFunc, Heap_Reservation) {
    if (rocrtst::SkipIfNotWsl("heap VA pools are reserved only by the WSL/DXG thunk")) return;
    HeapReservationTest hr;

    if (!RunCustomTestProlog(&hr)) return;
    hr.HeapReservationSurvivesConstrainedAddressSpace();
    RunCustomTestEpilog(&hr);
}

TEST(rocrtstFunc, TimeStamp_ConvertTickToSystemDomain) {
  TimeStamp ts;
  if (!RunCustomTestProlog(&ts)) return;
  ts.ConvertTickToSystemDomainTest();
  RunCustomTestEpilog(&ts);
}

TEST(rocrtstFunc, BarrierPkt_TimeStamp) {
    TimeStamp ts;
    RunCustomTestProlog(&ts);
    ts.BarrierPacketTimestampValidationTest();
    RunCustomTestEpilog(&ts);
}

TEST(rocrtstFunc, GpuCoreDump_DefaultPattern) {
    if (rocrtst::SkipOnWsl("GPU coredump-on-exception unavailable on WSL/DXG")) return;
    GpuCoreDumpTest gcd;
    if (!RunCustomTestProlog(&gcd)) return;
    gcd.TestDefaultPattern();
    RunCustomTestEpilog(&gcd);
}

TEST(rocrtstFunc, GpuCoreDump_CustomPattern) {
    if (rocrtst::SkipOnWsl("GPU coredump-on-exception unavailable on WSL/DXG")) return;
    GpuCoreDumpTest gcd;
    if (!RunCustomTestProlog(&gcd)) return;
    gcd.TestCustomPattern();
    RunCustomTestEpilog(&gcd);
}

TEST(rocrtstFunc, GpuCoreDump_DisableFlag) {
    if (rocrtst::SkipOnWsl("GPU coredump-on-exception unavailable on WSL/DXG")) return;
    GpuCoreDumpTest gcd;
    if (!RunCustomTestProlog(&gcd)) return;
    gcd.TestDisableFlag();
    RunCustomTestEpilog(&gcd);
}

TEST(rocrtstFunc, GpuCoreDump_PatternSubstitution) {
    if (rocrtst::SkipOnWsl("GPU coredump-on-exception unavailable on WSL/DXG")) return;
    GpuCoreDumpTest gcd;
    if (!RunCustomTestProlog(&gcd)) return;
    gcd.TestPatternSubstitution();
    RunCustomTestEpilog(&gcd);
}

TEST(rocrtstFunc, GpuCoreDump_InvalidPath) {
    if (rocrtst::SkipOnWsl("GPU coredump-on-exception unavailable on WSL/DXG")) return;
    GpuCoreDumpTest gcd;
    if (!RunCustomTestProlog(&gcd)) return;
    gcd.TestInvalidPath();
    RunCustomTestEpilog(&gcd);
}

TEST(rocrtstFunc, GpuCoreDump_ContentIntegrity) {
    if (rocrtst::SkipOnWsl("GPU coredump-on-exception unavailable on WSL/DXG")) return;
    GpuCoreDumpTest gcd;
    if (!RunCustomTestProlog(&gcd)) return;
    gcd.TestCoreDumpContentIntegrity();
    RunCustomTestEpilog(&gcd);
}

TEST(rocrtstFunc, GpuCoreDump_PipePattern) {
    if (rocrtst::SkipOnWsl("GPU coredump-on-exception unavailable on WSL/DXG")) return;
    GpuCoreDumpTest gcd;
    if (!RunCustomTestProlog(&gcd)) return;
    gcd.TestPipePattern();
    RunCustomTestEpilog(&gcd);
}

TEST(rocrtstFunc, FP_Exception_Shutdown) {
    FpExceptionShutdownTest fpx;
    if (!RunCustomTestProlog(&fpx)) return;
    fpx.TestShutdownSurvivesStrictFpEnv();
    RunCustomTestEpilog(&fpx);
}

TEST(rocrtstFunc, GL2_PersistingCache_QueryMax) {
    GL2CacheTest gl2;
    if (!RunCustomTestProlog(&gl2)) return;
    gl2.QueryMaxPersistingCacheSize();
    RunCustomTestEpilog(&gl2);
}

TEST(rocrtstFunc, GL2_PersistingCache_QueryRequest) {
    GL2CacheTest gl2;
    if (!RunCustomTestProlog(&gl2)) return;
    gl2.QueryRequestPersistingCacheSize();
    RunCustomTestEpilog(&gl2);
}

TEST(rocrtstFunc, GL2_PersistingCache_Set) {
    GL2CacheTest gl2;
    if (!RunCustomTestProlog(&gl2)) return;
    gl2.SetPersistingCacheSize();
    RunCustomTestEpilog(&gl2);
}

TEST(rocrtstFunc, GL2_PersistingCache_SetAndReadBack) {
    GL2CacheTest gl2;
    if (!RunCustomTestProlog(&gl2)) return;
    gl2.SetAndReadBackPersistingCacheSize();
    RunCustomTestEpilog(&gl2);
}

TEST(rocrtstFunc, GL2_PersistingCache_NegativeInvalidSize) {
    GL2CacheTest gl2;
    if (!RunCustomTestProlog(&gl2)) return;
    gl2.NegativeInvalidSize();
    RunCustomTestEpilog(&gl2);
}

TEST(rocrtstFunc, GL2_PersistingCache_NegativeCPUAgent) {
    GL2CacheTest gl2;
    if (!RunCustomTestProlog(&gl2)) return;
    gl2.NegativeCPUAgent();
    RunCustomTestEpilog(&gl2);
}

TEST(rocrtstFunc, Signal_Batch_Host_Pool) {
    SignalBatchTest batch_test;
    if (!RunCustomTestProlog(&batch_test)) return;
    batch_test.HostPoolBatch();
    RunCustomTestEpilog(&batch_test);
}

TEST(rocrtstFunc, Signal_Batch_Device_Pools) {
    SignalBatchTest batch_test;
    if (!RunCustomTestProlog(&batch_test)) return;
    batch_test.DevicePoolsFollowQuery();
    RunCustomTestEpilog(&batch_test);
}

TEST(rocrtstFunc, Signal_Batch_Async_Copy_Completion) {
    SignalBatchTest batch_test;
    if (!RunCustomTestProlog(&batch_test)) return;
    batch_test.AsyncCopyCompletesMember();
    RunCustomTestEpilog(&batch_test);
}

TEST(rocrtstFunc, Signal_Batch_Negative) {
    SignalBatchTest batch_test;
    if (!RunCustomTestProlog(&batch_test)) return;
    batch_test.NegativeArguments();
    RunCustomTestEpilog(&batch_test);
}

// Duplicate consumers stay invalid when interrupt waits are off. SetUp leaves
// HSA_ENABLE_INTERRUPT alone because enable_interrupt() defaults to false.
TEST(rocrtstFunc, Signal_Batch_Negative_InterruptDisabled) {
    RestoreEnvironmentVariable restore_interrupt("HSA_ENABLE_INTERRUPT");
    rocrtst::SetEnv("HSA_ENABLE_INTERRUPT", "0");
    SignalBatchTest batch_test;
    if (!RunCustomTestProlog(&batch_test)) return;
    batch_test.NegativeArguments();
    RunCustomTestEpilog(&batch_test);
}

TEST(rocrtstFunc, Signal_Batch_Agent_Queries) {
    SignalBatchTest batch_test;
    if (!RunCustomTestProlog(&batch_test)) return;
    batch_test.AgentQueries();
    RunCustomTestEpilog(&batch_test);
}

TEST(rocrtstFunc, Signal_Batch_Arena_Sharing) {
    SignalBatchTest batch_test;
    if (!RunCustomTestProlog(&batch_test)) return;
    batch_test.ArenasShareBlocks();
    RunCustomTestEpilog(&batch_test);
}

TEST(rocrtstFunc, Signal_Handle_Hints) {
    SignalBatchTest batch_test;
    if (!RunCustomTestProlog(&batch_test)) return;
    batch_test.HandleHints();
    RunCustomTestEpilog(&batch_test);
}

TEST(rocrtstFunc, Signal_Hints_Value_Binary) {
    SignalHintsTest hints_test;
    if (!RunCustomTestProlog(&hints_test)) return;
    hints_test.ValueBinary();
    RunCustomTestEpilog(&hints_test);
}

TEST(rocrtstFunc, Signal_Hints_Timestamps) {
    SignalHintsTest hints_test;
    if (!RunCustomTestProlog(&hints_test)) return;
    hints_test.Timestamps();
    RunCustomTestEpilog(&hints_test);
}

TEST(rocrtstFunc, Signal_Hints_Interrupts) {
    SignalHintsTest hints_test;
    if (!RunCustomTestProlog(&hints_test)) return;
    hints_test.Interrupts();
    RunCustomTestEpilog(&hints_test);
}

TEST(rocrtstFunc, Memory_Atomic_Add_Test) {
    MemoryAtomic ma(ADD);
    if (!RunCustomTestProlog(&ma)) return;
    ma.MemoryAtomicTest();
    RunCustomTestEpilog(&ma);
}

TEST(rocrtstFunc, Memory_Atomic_Sub_Test) {
    MemoryAtomic ma(SUB);
    if (!RunCustomTestProlog(&ma)) return;
    ma.MemoryAtomicTest();
    RunCustomTestEpilog(&ma);
}

TEST(rocrtstFunc, Memory_Atomic_And_Test) {
    MemoryAtomic ma(AND);
    if (!RunCustomTestProlog(&ma)) return;
    ma.MemoryAtomicTest();
    RunCustomTestEpilog(&ma);
}

TEST(rocrtstFunc, Memory_Atomic_Or_Test) {
    MemoryAtomic ma(OR);
    if (!RunCustomTestProlog(&ma)) return;
    ma.MemoryAtomicTest();
    RunCustomTestEpilog(&ma);
}

TEST(rocrtstFunc, Memory_Atomic_Xor_Test) {
    MemoryAtomic ma(XOR);
    if (!RunCustomTestProlog(&ma)) return;
    ma.MemoryAtomicTest();
    RunCustomTestEpilog(&ma);
}

TEST(rocrtstFunc, Memory_Atomic_Min_Test) {
    MemoryAtomic ma(MIN);
    if (!RunCustomTestProlog(&ma)) return;
    ma.MemoryAtomicTest();
    RunCustomTestEpilog(&ma);
}

TEST(rocrtstFunc, Memory_Atomic_Max_Test) {
    MemoryAtomic ma(MAX);
    if (!RunCustomTestProlog(&ma)) return;
    ma.MemoryAtomicTest();
    RunCustomTestEpilog(&ma);
}

TEST(rocrtstFunc, Memory_Atomic_Inc_Test) {
    MemoryAtomic ma(INC);
    if (!RunCustomTestProlog(&ma)) return;
    ma.MemoryAtomicTest();
    RunCustomTestEpilog(&ma);
}

TEST(rocrtstFunc, Memory_Atomic_Dec_Test) {
    MemoryAtomic ma(DEC);
    if (!RunCustomTestProlog(&ma)) return;
    ma.MemoryAtomicTest();
    RunCustomTestEpilog(&ma);
}

TEST(rocrtstFunc, Memory_Atomic_Xchg_Test) {
    MemoryAtomic ma(XCHG);
    if (!RunCustomTestProlog(&ma)) return;
    ma.MemoryAtomicTest();
    RunCustomTestEpilog(&ma);
}

TEST(rocrtstFunc, Memory_Fragment_Overlap_Test) {
    MemoryFragment mf;
    if (!RunCustomTestProlog(&mf)) return;
    mf.FragmentOverlapTest();
    RunCustomTestEpilog(&mf);
}

TEST(rocrtstFunc, Memory_Fragment_ZeroInit_Test) {
    MemoryFragment mf;
    if (!RunCustomTestProlog(&mf)) return;
    mf.FragmentZeroInitTest();
    RunCustomTestEpilog(&mf);
}

TEST(rocrtstFunc, Memory_Fragment_Coherence_Test) {
    MemoryFragment mf;
    if (!RunCustomTestProlog(&mf)) return;
    mf.FragmentCoherenceTest();
    RunCustomTestEpilog(&mf);
}

TEST(rocrtstFunc, Memory_Fragment_Device_Kernarg_Test) {
  MemoryFragment mf;
  if (!RunCustomTestProlog(&mf)) return;
  mf.FragmentDeviceKernargTest();
  RunCustomTestEpilog(&mf);
}

TEST(rocrtstFunc, Device_Mem_No_Host_Access_Default_Test) {
    DeviceMemNoHostAccess dm(false);
    if (!RunCustomTestProlog(&dm)) return;
    dm.CpuAccessTest();
    RunCustomTestEpilog(&dm);
}

TEST(rocrtstFunc, Device_Mem_No_Host_Access_Enabled_Test) {
    DeviceMemNoHostAccess dm(true);
    if (!RunCustomTestProlog(&dm)) return;
    dm.CpuAccessTest();
    RunCustomTestEpilog(&dm);
}

TEST(rocrtstFunc, DebugBasicTests) {
    DebugBasicTest mt;
    if (!RunCustomTestProlog(&mt)) return;
    mt.VectorAddDebugTrapTest();
    RunCustomTestEpilog(&mt);
}

// Trap Handler Tests (SWDEV-209233)
// Tests s_trap instruction handling and queue error callbacks.

TEST(rocrtstFunc, TrapHandler_NoTrap) {
    TrapHandlerTest th;
    if (!RunCustomTestProlog(&th)) return;
    th.TestNoTrap();
    RunCustomTestEpilog(&th);
}

TEST(rocrtstFunc, TrapHandler_Abort) {
    if (rocrtst::SkipOnWsl("GPU trap exceptions not delivered to runtime on WSL/DXG")) return;
    TrapHandlerTest th;
    if (!RunCustomTestProlog(&th)) return;
    th.TestTrapAbort();
    RunCustomTestEpilog(&th);
}

TEST(rocrtstFunc, TrapHandler_Generic) {
    if (rocrtst::SkipOnWsl("GPU trap exceptions not delivered to runtime on WSL/DXG")) return;
    TrapHandlerTest th;
    if (!RunCustomTestProlog(&th)) return;
    th.TestTrapGeneric();
    RunCustomTestEpilog(&th);
}

// s_trap 3 with no debugger attached is serviced by advancing the PC and
// resuming, so the kernel completes and no queue error is raised. The test
// asserts that clean completion.
TEST(rocrtstFunc, TrapHandler_Debugger) {
    if (rocrtst::SkipOnWsl("GPU trap exceptions not delivered to runtime on WSL/DXG")) return;
    TrapHandlerTest th;
    if (!RunCustomTestProlog(&th)) return;
    th.TestTrapDebugger();
    RunCustomTestEpilog(&th);
}

// A VM fault is reported through the AMD system event handler, not through
// the queue error callback, and it is not recoverable in-process. The test
// therefore lives in TrapHandlerFaultTest, which forks before hsa_init().
TEST(rocrtstFunc, TrapHandler_MemoryViolation) {
    if (rocrtst::SkipOnWsl("GPU VM faults not delivered to runtime on WSL/DXG")) return;
    TrapHandlerFaultTest thf;
    if (!RunCustomTestProlog(&thf)) return;
    thf.TestMemoryViolationReportsFaultEvent();
    RunCustomTestEpilog(&thf);
}

// 0xFFFFFFFF is a designated-illegal code word and is unallocated on gfx9
// through gfx12.5, so the encoding is valid on every supported generation.
// Faults the GPU on purpose: runs in the "isolated" category only.
TEST(rocrtstFunc, TrapHandler_IllegalInstruction) {
    if (rocrtst::SkipOnWsl("GPU trap exceptions not delivered to runtime on WSL/DXG")) return;
    TrapHandlerTest th;
    if (!RunCustomTestProlog(&th)) return;
    th.TestTrapIllegalInstruction();
    RunCustomTestEpilog(&th);
}

// The address is outside every aperture on gfx9 through gfx12.5. A hole
// access may be caught by the hole check (MEMVIOL, delivered as a queue
// exception) or by address translation (XNACK_ERROR, delivered as a VM
// fault). The second is not recoverable in-process, so this runs in the
// forking harness and accepts either.
// Faults the GPU on purpose: runs in the "isolated" category only.
TEST(rocrtstFunc, TrapHandler_ApertureViolation) {
    if (rocrtst::SkipOnWsl("GPU trap exceptions not delivered to runtime on WSL/DXG")) return;
    TrapHandlerFaultTest thf;
    if (!RunCustomTestProlog(&thf)) return;
    thf.TestApertureViolationFaults();
    RunCustomTestEpilog(&thf);
}

// PC Sampling Tests (AILIROCR-176)
// Coverage for the hsa_ven_amd_pcs_* extension. Skips cleanly on agents that
// do not advertise PC sampling support rather than failing.

TEST(rocrtstFunc, PcSampling_IterateConfigurations) {
    PcSamplingTest pcs;
    if (!RunCustomTestProlog(&pcs)) return;
    pcs.TestIterateConfigurations();
    RunCustomTestEpilog(&pcs);
}

TEST(rocrtstFunc, PcSampling_HostTrapSessionLifecycle) {
    PcSamplingTest pcs;
    if (!RunCustomTestProlog(&pcs)) return;
    pcs.TestHostTrapSessionLifecycle();
    RunCustomTestEpilog(&pcs);
}

TEST(rocrtstFunc, PcSampling_StochasticSessionLifecycle) {
    PcSamplingTest pcs;
    if (!RunCustomTestProlog(&pcs)) return;
    pcs.TestStochasticSessionLifecycle();
    RunCustomTestEpilog(&pcs);
}

TEST(rocrtstFunc, Memory_Alignment_Test) {
    MemoryAlignmentTest ma;
    if (!RunCustomTestProlog(&ma)) return;
    ma.MemoryPoolAlignment();
    RunCustomTestEpilog(&ma);
}

TEST(rocrtstFunc, Deallocation_Notifier_Test) {
    DeallocationNotifierTest notifier;
    RunGenericTest(&notifier);
}

TEST(rocrtstFunc, AgentPropertiesTests) {
    AgentPropTest propTest;
    if (!RunCustomTestProlog(&propTest)) return;
    propTest.QueryAgentUUID();
    propTest.QueryAgentClockCounters();
    propTest.QueryGpuShaderEngineTopology();
    propTest.QuerySystemInfo();
    propTest.QueryGpuAgentInfo();
    RunCustomTestEpilog(&propTest);
}

TEST(rocrtstFunc, GpuDiscoveryDeprecatedDoorbellTest) {
  if (rocrtst::SkipOnWsl("KFD topology sysfs (/sys/.../kfd/topology/nodes) unavailable on WSL/DXG")) return;
  // Verifies hsa_init() succeeds when deprecated GPUs (DoorbellType != 2) are
  // present. Regression test for: a single pre-Vega GPU (e.g. Polaris/gfx803)
  // would abort HSA initialization for ALL devices in the system.
  GpuDiscoveryDeprecatedTest gdt;
  RunGenericTest(&gdt);
}

TEST(rocrtstFunc, SvmMemory_Basic_Test) {
    SvmMemoryTestBasic smt;

    if (!RunCustomTestProlog(&smt)) return;
    smt.TestCreateDestroy();
    smt.TestSVMPrefetch();
    smt.TestSVMBatchDiscard();
    RunCustomTestEpilog(&smt);
}

TEST(rocrtstFunc, SvmMemory_Negative_Test) {
    SvmMemoryTestBasic smt;
    if (!RunCustomTestProlog(&smt)) return;
    smt.TestSVMDiscardNegative();
    RunCustomTestEpilog(&smt);
}

TEST(rocrtstFunc, SvmMemory_AccessedBy_All_Devices_Test) {
    SvmMemoryTestBasic smt;
    if (!RunCustomTestProlog(&smt)) return;
    smt.TestAccessedByAllDevices();
    RunCustomTestEpilog(&smt);
}

TEST(rocrtstFunc, SvmMemory_DiscardAndPrefetchBatch_Test) {
    SvmMemoryTestBasic smt;
    if (!RunCustomTestProlog(&smt)) return;
    smt.TestSVMDiscardAndPrefetchBatch();
    RunCustomTestEpilog(&smt);
}

TEST(rocrtstFunc, SvmMemory_DiscardAndPrefetchBatch_Perf_Test) {
    SvmMemoryTestBasic smt;
    if (!RunCustomTestProlog(&smt)) return;
    smt.TestSVMDiscardAndPrefetchBatchPerf();
    RunCustomTestEpilog(&smt);
}

TEST(rocrtstFunc, VirtMemory_Basic_Test) {
    VirtMemoryTestBasic vmt;

    if (!RunCustomTestProlog(&vmt)) return;
    vmt.TestCreateDestroy();
    vmt.TestRefCount();
    vmt.TestPartialMapping();
    RunCustomTestEpilog(&vmt);
}

TEST(rocrtstFunc, VirtMemory_Access_Test) {
    VirtMemoryTestBasic vmt;

    if (!RunCustomTestProlog(&vmt)) return;
    vmt.CPUAccessToGPUMemoryTest();
    vmt.GPUAccessToCPUMemoryTest();
    vmt.GPUAccessToGPUMemoryTest();
    vmt.ImportedShareableHandleSetAccessAfterFdClose();
    vmt.ExportShareableHandlePcieMapping();
    RunCustomTestEpilog(&vmt);
}

TEST(rocrtstFunc, VirtMemory_Accounting_Test) {
    if (rocrtst::SkipOnWsl("vmem MEMORY_AVAIL accounting unavailable on WSL/DXG")) return;
    VirtMemoryTestBasic vmt;

    if (!RunCustomTestProlog(&vmt)) return;
    vmt.MemoryAccountingTest();
    RunCustomTestEpilog(&vmt);
}

TEST(rocrtstFunc, VirtMemory_Aliasing_Test) {
    VirtMemoryTestBasic vmt;

    if (!RunCustomTestProlog(&vmt)) return;
    vmt.TestVirtAddressAlias();
    RunCustomTestEpilog(&vmt);
}

TEST(rocrtstFunc, VirtMemory_NonContiguousChunks_Test) {
  if (rocrtst::SkipOnWsl("CPU-agent vmem set_access unavailable on WSL/DXG")) return;
  VirtMemoryTestBasic vmt;

  if (!RunCustomTestProlog(&vmt)) return;
  vmt.NonContiguousChunks();
  RunCustomTestEpilog(&vmt);
}

TEST(rocrtstFunc, VirtMemory_GPUtoHostAccess_Test) {
  if (rocrtst::SkipOnWsl("CPU-agent vmem set_access unavailable on WSL/DXG")) return;
  VirtMemoryTestBasic vmt;

  if (!RunCustomTestProlog(&vmt)) return;
  vmt.TestGpuAccessToHostMemoryAllocation();
  RunCustomTestEpilog(&vmt);
}

TEST(rocrtstFunc, VirtMemory_Interprocess_DevicePool_Test) {
    VirtMemoryTestInterProcess vmt(PoolType::kDevicePool);
    if (!RunCustomTestProlog(&vmt)) return;
    RunCustomTestEpilog(&vmt);
}

TEST(rocrtstFunc, VirtMemory_Interprocess_HostPool_Test) {
    if (rocrtst::SkipOnWsl("host-pool cross-process VMM (dma-buf) unavailable on WSL/DXG")) return;
    VirtMemoryTestInterProcess vmt(PoolType::kCpuPool);
    if (!RunCustomTestProlog(&vmt)) return;
    RunCustomTestEpilog(&vmt);
}

// ROCM-35365: needs three GPUs. Skips otherwise.
TEST(rocrtstFunc, VirtMemory_Interprocess_PeerGpu_HostAccess_Test) {
    if (rocrtst::SkipOnWsl("CPU-agent vmem set_access unavailable on WSL/DXG")) return;
    VirtMemoryTestInterProcess vmt(PoolType::kPeerGpuHostAccess);
    if (!RunCustomTestProlog(&vmt)) return;
    RunCustomTestEpilog(&vmt);
}

TEST(rocrtstFunc, VirtMemory_FabricExport_Readiness_Test) {
  VirtMemoryTestBasic vmt;
  if (!RunCustomTestProlog(&vmt)) return;
  vmt.TestFabricExportAcceleratorReadiness();
  RunCustomTestEpilog(&vmt);
}

TEST(rocrtstFunc, VirtMemory_Imported_Handle_Pointer_Info_Test) {
  VirtMemoryTestBasic vmt;
  if (!RunCustomTestProlog(&vmt)) return;
  vmt.TestImportedHandlePointerInfo();
  RunCustomTestEpilog(&vmt);
}

TEST(rocrtstFunc, VirtMemory_Host_Backed_Alloc_Import_Info_Test) {
  VirtMemoryTestBasic vmt;
  if (!RunCustomTestProlog(&vmt)) return;
  vmt.TestHostBackedAllocImportInfo();
  RunCustomTestEpilog(&vmt);
}

TEST(rocrtstFunc, Loader_ReservedAddress_Test) {
  LoaderReservedAddressTest lra;
  if (!RunCustomTestProlog(&lra)) return;
  lra.LoadAtAddressTest();
  RunCustomTestEpilog(&lra);
}

// Self-modifying kernel code (ROCM-35671). The host rewrites one instruction
// of a loaded kernel between dispatches.
TEST(rocrtstFunc, SelfModifyingCode_ICacheInv) {
  SelfModifyingCodeTest smc;
  if (!RunCustomTestProlog(&smc)) return;
  smc.TestRewriteWithICacheInv();
  RunCustomTestEpilog(&smc);
}

// DISABLED: the kernel skips s_icache_inv, so a GPU that still caches the old
// instruction fails this. It shows what the enabled test guards against.
TEST(rocrtstFunc, DISABLED_SelfModifyingCode_NoICacheInv) {
  SelfModifyingCodeTest smc;
  if (!RunCustomTestProlog(&smc)) return;
  smc.TestRewriteWithoutICacheInv();
  RunCustomTestEpilog(&smc);
}

TEST(rocrtstFunc, Filter_Devices_Test) {
    FilterDevicesTest fd;
    if (!RunCustomTestProlog(&fd)) return;
    fd.TestRocrVisibleDevicesFiltering();
    RunCustomTestEpilog(&fd);
}

TEST(rocrtstFunc, Counted_Queue_Basic_Test) {
  CountedQueuesTest cq;
  if (!RunCustomTestProlog(&cq)) return;
  cq.CountedQueueBasicApiTest();
  RunCustomTestEpilog(&cq);
}

TEST(rocrtstFunc, Counted_Queue_Same_Priority_Max_Limit_Test) {
  CountedQueuesTest cq;
  if (!RunCustomTestProlog(&cq)) return;
  cq.CountedQueues_SamePriority_MaxLimitTest();
  RunCustomTestEpilog(&cq);
}

TEST(rocrtstFunc, Counted_Queue_Invalid_Args_Test) {
  CountedQueuesTest cq;
  if (!RunCustomTestProlog(&cq)) return;
  cq.InvalidArgsTest();
  RunCustomTestEpilog(&cq);
}

TEST(rocrtstFunc, Counted_Queue_Multiple_Priorities_Limit_Test) {
  CountedQueuesTest cq;
  if (!RunCustomTestProlog(&cq)) return;
  cq.CountedQueuesAllPrioritiesLimitTest();
  RunCustomTestEpilog(&cq);
}

TEST(rocrtstFunc, Counted_Queue_Set_Priority_Nack_Test) {
  CountedQueuesTest cq;
  if (!RunCustomTestProlog(&cq)) return;
  cq.CountedQueuesSetPriorityNackTest();
  RunCustomTestEpilog(&cq);
}

TEST(rocrtstFunc, Counted_Queue_Set_CUMask_Nack_Test) {
  CountedQueuesTest cq;
  if (!RunCustomTestProlog(&cq)) return;
  cq.CountedQueuesSetCUMaskNackTest();
  RunCustomTestEpilog(&cq);
}

TEST(rocrtstFunc, Counted_Queue_Dispatch_Test) {
  CountedQueuesTest cq;
  if (!RunCustomTestProlog(&cq)) return;
  cq.CountedQueuesDispatchTest();
  RunCustomTestEpilog(&cq);
}

TEST(rocrtstFunc, Counted_Queue_Multithreaded_Dispatch_Test) {
  CountedQueuesTest cq;
  if (!RunCustomTestProlog(&cq)) return;
  cq.CountedQueuesMultithreadedDispatchTest();
  RunCustomTestEpilog(&cq);
}

TEST(rocrtstFunc, Counted_Queue_Overflow_And_Wraparound_Test) {
  CountedQueuesTest cq;
  if (!RunCustomTestProlog(&cq)) return;
  cq.CountedQueuesOverflowWrapAroundTest();
  RunCustomTestEpilog(&cq);
}

TEST(rocrtstFunc, Queue_Create_SystemMem_Test) {
  QueueCreateTest qt;
  if (!RunCustomTestProlog(&qt)) return;
  qt.SystemMemQueueTest();
  RunCustomTestEpilog(&qt);
}

TEST(rocrtstFunc, Queue_Create_DeviceMem_RingBuf_Test) {
  QueueCreateTest qt;
  if (!RunCustomTestProlog(&qt)) return;
  qt.DeviceMemRingBufQueueTest();
  RunCustomTestEpilog(&qt);
}

TEST(rocrtstFunc, Queue_Create_Batch_Test) {
  QueueCreateTest qt;
  if (!RunCustomTestProlog(&qt)) return;
  qt.BatchQueueCreateTest();
  RunCustomTestEpilog(&qt);
}

TEST(rocrtstFunc, Queue_Create_SDMA_Create_Destroy_Test) {
  QueueCreateTest qt;
  if (!RunCustomTestProlog(&qt)) return;
  qt.SdmaQueueCreateDestroyTest();
  RunCustomTestEpilog(&qt);
}

TEST(rocrtstFunc, Queue_Create_Invalid_Args_Test) {
  QueueCreateTest qt;
  if (!RunCustomTestProlog(&qt)) return;
  qt.InvalidArgsTest();
  RunCustomTestEpilog(&qt);
}

TEST(rocrtstFunc, Queue_Create_Aql_Info_Test) {
  QueueCreateTest qt;
  if (!RunCustomTestProlog(&qt)) return;
  qt.AqlQueueInfoTest();
  RunCustomTestEpilog(&qt);
}

TEST(rocrtstFunc, Queue_Create_Aql_Priority_CuMask_Test) {
  QueueCreateTest qt;
  if (!RunCustomTestProlog(&qt)) return;
  qt.AqlQueuePriorityAndCuMaskTest();
  RunCustomTestEpilog(&qt);
}

#ifdef HSA_ENABLE_AMDCUID_SUPPORT
TEST(rocrtstFunc, Cuid_GPU_Validation_Test) {
  CuidTest ct;
  if (!RunCustomTestProlog(&ct)) return;
  ct.ValidateGpuCuidTest();
  RunCustomTestEpilog(&ct);
}
#endif

TEST(rocrtstNeg, Memory_Negative_Tests) {
    MemoryAllocateNegativeTest mt;
    if (!RunCustomTestProlog(&mt)) return;
    mt.ZeroMemoryAllocateTest();
    mt.MaxMemoryAllocateTest();

    // Disabled temporarily - Renable this test only
    // on recent GPUs - gfx94x+
    // mt.FreeQueueRingBufferTest();

    RunCustomTestEpilog(&mt);
}

TEST(rocrtstNeg, Queue_Validation_InvalidDimension) {
    QueueValidation qv(true, false, false, false, false);
    if (!RunCustomTestProlog(&qv)) return;
    qv.QueueValidationForInvalidDimension();
    RunCustomTestEpilog(&qv);
}

TEST(rocrtstNeg, Queue_Validation_InvalidGroupMemory) {
    QueueValidation qv(false, true, false, false, false);
    if (!RunCustomTestProlog(&qv)) return;
    qv.QueueValidationInvalidGroupMemory();
    RunCustomTestEpilog(&qv);
}

TEST(rocrtstNeg, Queue_Validation_InvalidKernelObject) {
    QueueValidation qv(false, false, true, false, false);
    if (!RunCustomTestProlog(&qv)) return;
    qv.QueueValidationForInvalidKernelObject();
    RunCustomTestEpilog(&qv);
}

TEST(rocrtstNeg, Queue_Validation_InvalidPacket) {
    QueueValidation qv(false, false, false, true, false);
    if (!RunCustomTestProlog(&qv)) return;
    qv.QueueValidationForInvalidPacket();
    RunCustomTestEpilog(&qv);
}

TEST(rocrtstNeg, Queue_Validation_InvalidWorkGroupSize) {
    QueueValidation qv(false, false, false, false, true);
    if (!RunCustomTestProlog(&qv)) return;
    qv.QueueValidationForInvalidWorkGroupSize();
    RunCustomTestEpilog(&qv);
}

TEST(rocrtstStress, Memory_Concurrent_Allocate_Test) {
    MemoryConcurrentTest mt(true, false, false);
    if (!RunCustomTestProlog(&mt)) return;
    mt.MemoryConcurrentAllocate();
    RunCustomTestEpilog(&mt);
}

TEST(rocrtstStress, Memory_Concurrent_Free_Test) {
    MemoryConcurrentTest mt(false, true, false);
    if (!RunCustomTestProlog(&mt)) return;
    mt.MemoryConcurrentFree();
    RunCustomTestEpilog(&mt);
}

TEST(rocrtstStress, Memory_Concurrent_Pool_Info_Test) {
    MemoryConcurrentTest mt(false, false, true);
    if (!RunCustomTestProlog(&mt)) return;
    mt.MemoryConcurrentPoolGetInfo();
    RunCustomTestEpilog(&mt);
}

TEST(rocrtstStress, Queue_Add_Write_Index_ConcurrentTest) {
    QueueWriteIndexConcurrentTest Qw(true, false, false);
    if (!RunCustomTestProlog(&Qw)) return;
    Qw.QueueAddWriteIndexAtomic();
    RunCustomTestEpilog(&Qw);
}

TEST(rocrtstStress, Queue_CAS_Write_Index_ConcurrentTest) {
    QueueWriteIndexConcurrentTest Qw(false, true, false);
    if (!RunCustomTestProlog(&Qw)) return;
    Qw.QueueCasWriteIndexAtomic();
    RunCustomTestEpilog(&Qw);
}

TEST(rocrtstStress, Queue_LoadStore_Write_Index_ConcurrentTest) {
    QueueWriteIndexConcurrentTest Qw(false, false, true);
    if (!RunCustomTestProlog(&Qw)) return;
    Qw.QueueLoadStoreWriteIndexAtomic();
    RunCustomTestEpilog(&Qw);
}

// Memory_Async_Copy_Blit repeats Memory_Async_Copy with HSA_ENABLE_SDMA=0 so
// the copies go through the blit kernels. If the caller already exported
// HSA_ENABLE_SDMA=0, the plain test is a blit run too, so the Blit test is
// skipped once the plain test has run in this process.
//
// There is no Blit variant of Memory_Async_Copy_On_Engine: with SDMA disabled
// the runtime forces every on-engine copy onto the device-to-device blit, so
// the engine selection that test exercises has no effect.
static bool sAsyncCopyRan = false;

static bool SkipBlitDuplicate(bool plain_test_ran) {
  const char* sdma = rocrtst::GetEnv("HSA_ENABLE_SDMA");
  if (!plain_test_ran || sdma == nullptr || std::string(sdma) != "0") return false;
  return rocrtst::SkipCurrentTest("HSA_ENABLE_SDMA=0 is already exported and the "
                                  "non-Blit test already ran");
}

TEST(rocrtstPerf, Memory_Async_Copy) {
  sAsyncCopyRan = true;
  MemoryAsyncCopy mac;
  // To do full test, uncomment this:
  //  mac.set_full_test(true);
  // To test only 1 path, add lines like this:
  //  mac.set_src_pool(<src pool id>);
  //  mac.set_dst_pool(<dst pool id>);
  // The default is to and from the cpu to 1 gpu, and to/from a gpu to
  // another gpu
  RunGenericTest(&mac);
}

TEST(rocrtstPerf, Memory_Async_Copy_Blit) {
  if (SkipBlitDuplicate(sAsyncCopyRan)) return;
  // Declared before the test object so the variable is restored after Close().
  RestoreEnvironmentVariable restore_sdma("HSA_ENABLE_SDMA");
  rocrtst::SetEnv("HSA_ENABLE_SDMA", "0");
  MemoryAsyncCopy mac;
  RunGenericTest(&mac);
}

TEST(rocrtstPerf, Memory_Async_Copy_On_Engine) {
    MemoryAsyncCopyOnEngine mac;
    RunGenericTest(&mac);
}

// concurrent async copy tests using MemoryAsyncCopy infrastructure
TEST(rocrtstPerf, Memory_Async_Copy_Concurrent) {
  MemoryAsyncCopy mac;
  mac.set_skip_benchmark_run(true);  // Run() should stay minimal; see memory_async_copy.h
  if (!RunCustomTestProlog(&mac)) return;
  mac.TestConcurrentAsyncCopy();
  RunCustomTestEpilog(&mac);
}

TEST(rocrtstPerf, Memory_Async_Copy_Multi_GPU_P2P) {
  MemoryAsyncCopy mac;
  mac.set_skip_benchmark_run(true);  // Run() should stay minimal; see memory_async_copy.h
  if (!RunCustomTestProlog(&mac)) return;
  mac.TestMultiGpuP2P();
  RunCustomTestEpilog(&mac);
}

TEST(rocrtstPerf, ENQUEUE_LATENCY) {
  EnqueueLatency singlePacketequeue(true);
  EnqueueLatency multiPacketequeue(false);
  RunGenericTest(&singlePacketequeue);
  RunGenericTest(&multiPacketequeue);
}

// DISABLED: Requires NUMA hardware, libnuma, and ENABLE_COPY_NUMA compile flag.
#if ENABLE_COPY_NUMA
TEST(rocrtstPerf, DISABLED_Memory_Async_Copy_NUMA) {
  MemoryAsyncCopyNUMA numa;
  RunGenericTest(&numa);
}
#endif

TEST(rocrtstPerf, AQL_Dispatch_Time_Single_SpinWait) {
  DispatchTime dt(true, true);
  RunGenericTest(&dt);
}

TEST(rocrtstPerf, AQL_Dispatch_Time_Single_Interrupt) {
  DispatchTime dt(false, true);
  RunGenericTest(&dt);
}

TEST(rocrtstPerf, AQL_Dispatch_Time_Multi_SpinWait) {
  DispatchTime dt(true, false);
  RunGenericTest(&dt);
}

TEST(rocrtstPerf, AQL_Dispatch_Time_Multi_Interrupt) {
  DispatchTime dt(false, false);
  RunGenericTest(&dt);
}

TEST(rocrtstPerf, Agent_Preload_Latency) {
  AgentPreloadTest apt;
  RunGenericTest(&apt);
}

TEST(rocrtstPerf, Signal_Hint_Cost) {
  SignalHintCost hint_cost;
  RunGenericTest(&hint_cost);
}


int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);

  // Initialize environment configuration (must be done first)
  rocrtst::EnvironmentConfig::getInstance().initialize();

  // Initialize platform-aware test filtering
  rocrtst::TestFilterManager& filterMgr =
      rocrtst::TestFilterManager::getInstance();

  // Locate config file (matches hsaco file search pattern)
  std::string configPath = rocrtst::LocateConfigFile();
  filterMgr.initialize(configPath);

  // Display platform information
  rocrtst::PlatformType platform = filterMgr.getPlatform();
  std::cout << "========================================================\n";
  std::cout << "ROC Runtime Test Suite\n";
  std::cout << "Platform detected: "
            << rocrtst::PlatformDetector::platformName(platform) << '\n';
  std::cout << "Configuration: " << filterMgr.getConfigPath() << '\n';

  std::vector<std::string> activeGroups = filterMgr.getActiveGroups();
  if (!activeGroups.empty()) {
    std::cout << "Active groups: ";
    for (size_t i = 0; i < activeGroups.size(); ++i) {
      std::cout << activeGroups[i];
      if (i < activeGroups.size() - 1) std::cout << ", ";
    }
    std::cout << '\n';
  }
  std::cout << "========================================================\n";

  if (rocrtst::isEmuModeEnabled()) {
    std::cout << "--- Emulation build ---" << std::endl;
  }

  RocrTstGlobals settings;

  // Set some default values
  settings.verbosity = 1;
  settings.monitor_verbosity = 0;
  settings.num_iterations = 5;

  if (ProcessCmdline(&settings, argc, argv)) {
    return 1;
  }
  sRocrtstGlvalues = &settings;

  if (settings.monitor_verbosity > 0) {
    amdsmi_status_t amdsmi_ret = amdsmi_init(AMDSMI_INIT_AMD_GPUS);
    if (amdsmi_ret != AMDSMI_STATUS_SUCCESS) {
      std::cout << "Failed to initialize AMD smi" << std::endl;
      return 1;
    }
    DumpMonitorInfo();
  }

  int result = RUN_ALL_TESTS();

  // Print skipped test summary (grouped by reason)
  rocrtst::SkippedTestTracker::getInstance().printSummary(
      rocrtst::PlatformDetector::platformName(
          rocrtst::TestFilterManager::getInstance().getPlatform()));

  return result;
}
