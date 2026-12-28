// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "perf_cntr_read_write.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <thread>  // NOLINT
#include <vector>

#include "amd_smi/amdsmi.h"
#include "rocm_smi/rocm_smi_utils.h"
#include "test_common.h"

PerfCntrEvtGrp::PerfCntrEvtGrp(amdsmi_event_group_t grp, uint32_t first, uint32_t last,
                               std::string name)
    : grp_(grp), first_evt_(first), last_evt_(last), name_(name) {
  num_events_ = last_evt_ - first_evt_ + 1;
}

PerfCntrEvtGrp::~PerfCntrEvtGrp() {}

// Add new event groups to test here
#define PC_EVT_GRP(SHRT, NAME)                                                                  \
  PerfCntrEvtGrp(AMDSMI_EVNT_GRP_##SHRT, AMDSMI_EVNT_##SHRT##_FIRST, AMDSMI_EVNT_##SHRT##_LAST, \
                 NAME)
static const std::vector<PerfCntrEvtGrp> s_event_groups = {
    PC_EVT_GRP(XGMI, "XGMI"), PC_EVT_GRP(XGMI_DATA_OUT, "XGMI_DATA_OUT")};

TestPerfCntrReadWrite::TestPerfCntrReadWrite() : TestBase() {
  set_title("AMDSMI Performance Counter Read/Write Test");
  set_description(
      "The Performance counter tests verify that performance"
      " counters can be controlled and read properly.");
}

TestPerfCntrReadWrite::~TestPerfCntrReadWrite(void) {}

void TestPerfCntrReadWrite::SetUp(void) {
  TestBase::SetUp();

  return;
}

void TestPerfCntrReadWrite::DisplayTestInfo(void) { TestBase::DisplayTestInfo(); }

void TestPerfCntrReadWrite::DisplayResults(void) const {
  TestBase::DisplayResults();
  return;
}

void TestPerfCntrReadWrite::Close() {
  // This will close handles opened within amdsmitst utility calls and call
  // amdsmi_shut_down(), so it should be done after other hsa cleanup
  TestBase::Close();
}

#define AMDSMI_EVNT_ENUM_FIRST(GRP_NAME) AMDSMI_EVNT_##GRP_NAME##_FIRST
#define AMDSMI_EVNT_ENUM_LAST(GRP_NAME) AMDSMI_EVNT_##GRP_NAME##_LAST

// Refactor this to handle different event groups once we have > 1 event group

void TestPerfCntrReadWrite::CountEvents(amdsmi_processor_handle dv_ind, amdsmi_event_type_t evnt,
                                        amdsmi_counter_value_t* val, int32_t sleep_sec) {
  amdsmi_event_handle_t evt_handle;
  amdsmi_status_t ret;

  DISPLAY_AMDSMI_API("amdsmi_gpu_create_counter", "", VERB(STANDARD));
  ret = amdsmi_gpu_create_counter(dv_ind, static_cast<amdsmi_event_type_t>(evnt), &evt_handle);
  DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, ret, AMDSMI_STATUS_SUCCESS);
  CHK_ERR_ASRT(ret)

  // Note that amdsmi_gpu_create_counter() should never return
  // AMDSMI_STATUS_NOT_SUPPORTED. It will return AMDSMI_STATUS_OUT_OF_RESOURCES
  // if it is unable to create a counter.
  DISPLAY_AMDSMI_API("amdsmi_gpu_create_counter", "", VERB(STANDARD));
  ret = amdsmi_gpu_create_counter(dv_ind, static_cast<amdsmi_event_type_t>(evnt), nullptr);
  DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, ret, AMDSMI_STATUS_INVAL);
  ASSERT_EQ(ret, AMDSMI_STATUS_INVAL);

  DISPLAY_AMDSMI_API("amdsmi_gpu_control_counter", "", VERB(STANDARD));
  ret = amdsmi_gpu_control_counter(evt_handle, AMDSMI_CNTR_CMD_START, nullptr);
  DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, ret, AMDSMI_STATUS_INVAL);
  if (ret == AMDSMI_STATUS_NOT_SUPPORTED) {
    // The caller skips unsupported events, so free the counter first. Don't
    // check the result: stopping a counter that never started fails, but the
    // counter is freed anyway.
    amdsmi_gpu_destroy_counter(evt_handle);
    throw AMDSMI_STATUS_NOT_SUPPORTED;
  } else {
    CHK_ERR_ASRT(ret)
  }
  if (sleep_sec < 0) sleep_sec = 0;
  sleep(static_cast<uint32_t>(sleep_sec));

  DISPLAY_AMDSMI_API("amdsmi_gpu_read_counter", "", VERB(STANDARD));
  ret = amdsmi_gpu_read_counter(evt_handle, val);
  DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, ret, AMDSMI_STATUS_SUCCESS);
  CHK_ERR_ASRT(ret)

  IF_VERB(STANDARD) {
    std::cout << "\t\t\tValue: " << val->value << std::endl;
    std::cout << "\t\t\tTime Enabled (nS): " << val->time_enabled << std::endl;
    std::cout << "\t\t\tTime Running (nS): " << val->time_running << std::endl;
    std::cout << "\t\t\tEvents/Second Running: "
              << static_cast<float>(val->value) / static_cast<float>(val->time_running)
              << std::endl;
  }
  DISPLAY_AMDSMI_API("amdsmi_gpu_destroy_counter", "", VERB(STANDARD));
  ret = amdsmi_gpu_destroy_counter(evt_handle);
  DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, ret, AMDSMI_STATUS_SUCCESS);
  CHK_ERR_ASRT(ret)
}

static const uint64_t kGigByte = 1073741824;  // 1024^3
static const uint64_t kGig = 1000000000;

static const uint64_t kVg20Level1Bandwidth = 23;  // 23 GB/sec

void TestPerfCntrReadWrite::testEventsIndividually(amdsmi_processor_handle dv_ind) {
  amdsmi_status_t ret;
  amdsmi_counter_value_t val;
  uint64_t throughput;

  std::cout << "Test events sequentially (device " << dv_ind << ")" << std::endl;

  auto utiliz = [&](amdsmi_event_type_t evt, uint32_t chan) {
    IF_VERB(STANDARD) {
      std::cout << "****************************" << std::endl;
      std::cout << "Test XGMI Link Utilization (channel " << chan << ")" << std::endl;
      std::cout << "****************************" << std::endl;
      std::cout << "Assumed Level 1 Bandwidth: " << kVg20Level1Bandwidth << "GB/sec" << std::endl;
    }
    uint32_t tmp_verbosity = verbosity();
    set_verbosity(0);
    for (int i = 0; i < 5; ++i) {
      std::cout << "\t\tPass " << i << ":" << std::endl;

      CountEvents(dv_ind, evt, &val, 1);
      double coll_time_sec = static_cast<double>(val.time_running) / kGig;
      throughput = static_cast<uint64_t>(static_cast<double>((val.value * 32L)) / coll_time_sec);
      std::cout << "\t\t\tCollected events for " << coll_time_sec << " seconds" << std::endl;
      std::cout << "\t\t\tEvents collected: " << val.value << std::endl;
      std::cout << "\t\t\tXGMI throughput: " << throughput << " bytes/second" << std::endl;
      std::cout << "\t\t\tXGMI Channel Utilization: "
                << static_cast<double>(100 * throughput) /
                       static_cast<double>(kVg20Level1Bandwidth * kGigByte)
                << "%" << std::endl;
      std::cout << "\t\t\t****" << std::endl;
    }
    set_verbosity(tmp_verbosity);
  };

  IF_VERB(STANDARD) {
    std::cout << "****************************" << std::endl;
    std::cout << "Test each event individually" << std::endl;
    std::cout << "****************************" << std::endl;
  }
  for (PerfCntrEvtGrp grp : s_event_groups) {
    DISPLAY_AMDSMI_API("amdsmi_gpu_counter_group_supported", "", VERB(STANDARD));
    ret = amdsmi_gpu_counter_group_supported(dv_ind, grp.group());
    DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, ret, AMDSMI_STATUS_SUCCESS);
    if (ret == AMDSMI_STATUS_NOT_SUPPORTED) {
      continue;
    }

    IF_VERB(STANDARD) { std::cout << "Testing Event Group " << grp.name() << std::endl; }
    if (grp.group() == AMDSMI_EVNT_GRP_XGMI_DATA_OUT) {
      utiliz(AMDSMI_EVNT_XGMI_DATA_OUT_0, 0);
      utiliz(AMDSMI_EVNT_XGMI_DATA_OUT_1, 1);
      utiliz(AMDSMI_EVNT_XGMI_DATA_OUT_2, 2);
      utiliz(AMDSMI_EVNT_XGMI_DATA_OUT_3, 3);
      utiliz(AMDSMI_EVNT_XGMI_DATA_OUT_4, 4);
      utiliz(AMDSMI_EVNT_XGMI_DATA_OUT_5, 5);
    } else if (grp.group() == AMDSMI_EVNT_GRP_XGMI) {
      utiliz(AMDSMI_EVNT_XGMI_1_BEATS_TX, 1);
      utiliz(AMDSMI_EVNT_XGMI_0_BEATS_TX, 0);
    }
    for (uint32_t evnt = grp.first_evt(); evnt <= grp.last_evt(); ++evnt) {
      IF_VERB(STANDARD) { std::cout << "\tTesting Event Type " << evnt << std::endl; }
      CountEvents(dv_ind, static_cast<amdsmi_event_type_t>(evnt), &val);
    }
  }
}

void TestPerfCntrReadWrite::testEventsSimultaneously(amdsmi_processor_handle dv_ind) {
  amdsmi_status_t ret;
  amdsmi_counter_value_t val;
  uint32_t avail_counters;

  IF_VERB(STANDARD) {
    std::cout << "****************************" << std::endl;
    std::cout << "Test events simultaneously (device " << dv_ind << ")" << std::endl;
    std::cout << "****************************" << std::endl;
  }

  /* This code is a little convoluted. The reason is that it is meant to test
   * having multiple events being used at one time, rather than sequentially
   * handling 1 event at a time.
   */
  for (PerfCntrEvtGrp grp : s_event_groups) {
    DISPLAY_AMDSMI_API("amdsmi_gpu_counter_group_supported", "", VERB(STANDARD));
    ret = amdsmi_gpu_counter_group_supported(dv_ind, grp.group());
    DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, ret, AMDSMI_STATUS_SUCCESS);
    if (ret == AMDSMI_STATUS_NOT_SUPPORTED) {
      continue;
    }

    IF_VERB(STANDARD) { std::cout << "Testing Event Group " << grp.name() << std::endl; }

    DISPLAY_AMDSMI_API("amdsmi_get_gpu_available_counters", "", VERB(STANDARD));
    ret = amdsmi_get_gpu_available_counters(dv_ind, grp.group(), &avail_counters);
    DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, ret, AMDSMI_STATUS_SUCCESS);
    IF_VERB(STANDARD) { std::cout << "Available Counters: " << avail_counters << std::endl; }
    CHK_ERR_ASRT(ret)

    std::shared_ptr<amdsmi_event_handle_t> evt_handle(
        new amdsmi_event_handle_t[avail_counters], std::default_delete<amdsmi_event_handle_t[]>());

    uint32_t tmp, j;
    uint32_t num_created = 0;

    for (uint32_t evnt = grp.first_evt(); evnt <= grp.last_evt(); evnt += avail_counters) {
      IF_VERB(STANDARD) { std::cout << "\tTesting Event Type " << evnt << std::endl; }
      IF_VERB(STANDARD) { std::cout << "\tCreating events..." << std::endl; }
      for (j = 0; j < avail_counters; ++j) {
        tmp = static_cast<amdsmi_event_type_t>(evnt + j);

        if (tmp > grp.last_evt()) {
          break;
        }

        IF_VERB(STANDARD) { std::cout << "\tEvent Type " << tmp << std::endl; }

        DISPLAY_AMDSMI_API("amdsmi_gpu_create_counter", "", VERB(STANDARD));
        ret = amdsmi_gpu_create_counter(dv_ind, static_cast<amdsmi_event_type_t>(tmp),
                                        &evt_handle.get()[j]);
        DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, ret, AMDSMI_STATUS_SUCCESS);
        CHK_ERR_ASRT(ret)
      }
      num_created = j;
      IF_VERB(STANDARD) { std::cout << "\tStart Counters..." << std::endl; }
      uint32_t tmp_cntrs;

      for (j = 0; j < num_created; ++j) {
        tmp = static_cast<amdsmi_event_type_t>(evnt + j);

        DISPLAY_AMDSMI_API("amdsmi_gpu_control_counter", "", VERB(STANDARD));
        ret = amdsmi_gpu_control_counter(evt_handle.get()[j], AMDSMI_CNTR_CMD_START, nullptr);
        DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, ret, AMDSMI_STATUS_SUCCESS);
        CHK_ERR_ASRT(ret)

        DISPLAY_AMDSMI_API("amdsmi_get_gpu_available_counters", "", VERB(STANDARD));
        ret = amdsmi_get_gpu_available_counters(dv_ind, grp.group(), &tmp_cntrs);
        DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, ret, AMDSMI_STATUS_SUCCESS);
        CHK_ERR_ASRT(ret)
        ASSERT_EQ(tmp_cntrs, (avail_counters - j - 1));
      }

      sleep(1);

      IF_VERB(STANDARD) { std::cout << "\tRead Counters..." << std::endl; }
      for (j = 0; j < num_created; ++j) {
        tmp = static_cast<amdsmi_event_type_t>(evnt + j);

        DISPLAY_AMDSMI_API("amdsmi_gpu_read_counter", "", VERB(STANDARD));
        ret = amdsmi_gpu_read_counter(evt_handle.get()[j], &val);
        DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, ret, AMDSMI_STATUS_SUCCESS);
        CHK_ERR_ASRT(ret)

        IF_VERB(STANDARD) {
          std::cout << "\tCounter: " << tmp << std::endl;
          std::cout << "\tSuccessfully read value: " << std::endl;
          std::cout << "\t\tValue: " << val.value << std::endl;
          std::cout << "\t\tTime Enabled: " << val.time_enabled << std::endl;
          std::cout << "\t\tTime Running: " << val.time_running << std::endl;
        }
      }
      for (j = 0; j < num_created; ++j) {
        DISPLAY_AMDSMI_API("amdsmi_gpu_destroy_counter", "", VERB(STANDARD));
        ret = amdsmi_gpu_destroy_counter(evt_handle.get()[j]);
        DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, ret, AMDSMI_STATUS_SUCCESS);
        CHK_ERR_ASRT(ret)
      }
    }
  }
}

// A destroyed handle must stay invalid after another counter is created, which
// may reuse its memory, and must not reach that new counter.
void TestPerfCntrReadWrite::testDestroyedHandle(amdsmi_processor_handle dv_ind) {
  amdsmi_event_handle_t old_handle;
  amdsmi_event_handle_t new_handle;
  amdsmi_counter_value_t val;
  amdsmi_status_t ret;

  IF_VERB(STANDARD) {
    std::cout << "****************************" << std::endl;
    std::cout << "Test destroyed event handle (device " << dv_ind << ")" << std::endl;
    std::cout << "****************************" << std::endl;
  }

  ret = amdsmi_gpu_create_counter(dv_ind, AMDSMI_EVNT_XGMI_0_NOP_TX, &old_handle);
  ASSERT_EQ(ret, AMDSMI_STATUS_SUCCESS) << "received " << smi_amdgpu_get_status_string(ret, false);
  // Stopping a counter that never started fails, but the counter is freed anyway.
  ret = amdsmi_gpu_destroy_counter(old_handle);
  ASSERT_NE(ret, AMDSMI_STATUS_INVAL) << "received " << smi_amdgpu_get_status_string(ret, false);

  ret = amdsmi_gpu_create_counter(dv_ind, AMDSMI_EVNT_XGMI_0_NOP_TX, &new_handle);
  ASSERT_EQ(ret, AMDSMI_STATUS_SUCCESS) << "received " << smi_amdgpu_get_status_string(ret, false);
  EXPECT_NE(old_handle, new_handle);

  ret = amdsmi_gpu_read_counter(old_handle, &val);
  EXPECT_EQ(ret, AMDSMI_STATUS_INVAL) << "received " << smi_amdgpu_get_status_string(ret, false);
  ret = amdsmi_gpu_control_counter(old_handle, AMDSMI_CNTR_CMD_START, nullptr);
  EXPECT_EQ(ret, AMDSMI_STATUS_INVAL) << "received " << smi_amdgpu_get_status_string(ret, false);
  ret = amdsmi_gpu_control_counter(old_handle, AMDSMI_CNTR_CMD_STOP, nullptr);
  EXPECT_EQ(ret, AMDSMI_STATUS_INVAL) << "received " << smi_amdgpu_get_status_string(ret, false);
  ret = amdsmi_gpu_destroy_counter(old_handle);
  EXPECT_EQ(ret, AMDSMI_STATUS_INVAL) << "received " << smi_amdgpu_get_status_string(ret, false);

  // The new counter must have survived the destroy of the old handle.
  ret = amdsmi_gpu_destroy_counter(new_handle);
  EXPECT_NE(ret, AMDSMI_STATUS_INVAL) << "received " << smi_amdgpu_get_status_string(ret, false);
  ret = amdsmi_gpu_read_counter(new_handle, &val);
  EXPECT_EQ(ret, AMDSMI_STATUS_INVAL) << "received " << smi_amdgpu_get_status_string(ret, false);
}

// Two concurrent destroys of one handle: exactly one frees the counter.
void TestPerfCntrReadWrite::testConcurrentDestroy(amdsmi_processor_handle dv_ind) {
  for (int i = 0; i < 200; ++i) {
    amdsmi_event_handle_t handle;
    amdsmi_status_t ret = amdsmi_gpu_create_counter(dv_ind, AMDSMI_EVNT_XGMI_0_NOP_TX, &handle);
    ASSERT_EQ(ret, AMDSMI_STATUS_SUCCESS)
        << "received " << smi_amdgpu_get_status_string(ret, false);

    std::atomic<bool> go{false};
    amdsmi_status_t first;
    amdsmi_status_t second;
    std::thread t1([&] {
      while (!go) {
      }
      first = amdsmi_gpu_destroy_counter(handle);
    });
    std::thread t2([&] {
      while (!go) {
      }
      second = amdsmi_gpu_destroy_counter(handle);
    });
    go = true;
    t1.join();
    t2.join();
    ASSERT_EQ((first == AMDSMI_STATUS_INVAL) + (second == AMDSMI_STATUS_INVAL), 1)
        << "iteration " << i << ": destroy returned " << first << " ("
        << smi_amdgpu_get_status_string(first, false) << ") and " << second << " ("
        << smi_amdgpu_get_status_string(second, false) << ")";
  }
}

// Reads and controls racing a destroy of the same handle must not crash, and the
// handle must be dead afterwards.
void TestPerfCntrReadWrite::testUseRacingDestroy(amdsmi_processor_handle dv_ind) {
  for (int i = 0; i < 100; ++i) {
    amdsmi_event_handle_t handle;
    amdsmi_status_t ret = amdsmi_gpu_create_counter(dv_ind, AMDSMI_EVNT_XGMI_0_NOP_TX, &handle);
    ASSERT_EQ(ret, AMDSMI_STATUS_SUCCESS)
        << "received " << smi_amdgpu_get_status_string(ret, false);

    std::atomic<bool> go{false};
    std::thread user([&] {
      amdsmi_counter_value_t val;
      while (!go) {
      }
      for (int j = 0; j < 8; ++j) {
        amdsmi_gpu_read_counter(handle, &val);
        amdsmi_gpu_control_counter(handle, AMDSMI_CNTR_CMD_START, nullptr);
        amdsmi_gpu_control_counter(handle, AMDSMI_CNTR_CMD_STOP, nullptr);
      }
    });
    std::thread destroyer([&] {
      while (!go) {
      }
      amdsmi_gpu_destroy_counter(handle);
    });
    go = true;
    user.join();
    destroyer.join();

    amdsmi_counter_value_t val;
    ret = amdsmi_gpu_read_counter(handle, &val);
    EXPECT_EQ(ret, AMDSMI_STATUS_INVAL)
        << "iteration " << i << ", received " << smi_amdgpu_get_status_string(ret, false);
    ret = amdsmi_gpu_control_counter(handle, AMDSMI_CNTR_CMD_START, nullptr);
    EXPECT_EQ(ret, AMDSMI_STATUS_INVAL)
        << "iteration " << i << ", received " << smi_amdgpu_get_status_string(ret, false);
    ret = amdsmi_gpu_destroy_counter(handle);
    EXPECT_EQ(ret, AMDSMI_STATUS_INVAL)
        << "iteration " << i << ", received " << smi_amdgpu_get_status_string(ret, false);
  }
}

// INVAL, or NOT_INIT should the counter APIs ever check for initialization first.
static bool IsInvalOrNotInit(amdsmi_status_t ret) {
  return ret == AMDSMI_STATUS_INVAL || ret == AMDSMI_STATUS_NOT_INIT;
}

// The final shutdown frees every counter, so a handle must not outlive it.
void TestPerfCntrReadWrite::testHandleAfterShutdown(amdsmi_processor_handle dv_ind) {
  amdsmi_event_handle_t handle;
  amdsmi_counter_value_t val;

  amdsmi_status_t ret = amdsmi_gpu_create_counter(dv_ind, AMDSMI_EVNT_XGMI_0_NOP_TX, &handle);
  ASSERT_EQ(ret, AMDSMI_STATUS_SUCCESS) << "received " << smi_amdgpu_get_status_string(ret, false);
  ret = amdsmi_shut_down();
  ASSERT_EQ(ret, AMDSMI_STATUS_SUCCESS) << "received " << smi_amdgpu_get_status_string(ret, false);

  ret = amdsmi_gpu_read_counter(handle, &val);
  EXPECT_PRED1(IsInvalOrNotInit, ret) << "received " << smi_amdgpu_get_status_string(ret, false);
  ret = amdsmi_gpu_control_counter(handle, AMDSMI_CNTR_CMD_START, nullptr);
  EXPECT_PRED1(IsInvalOrNotInit, ret) << "received " << smi_amdgpu_get_status_string(ret, false);
  ret = amdsmi_gpu_destroy_counter(handle);
  EXPECT_PRED1(IsInvalOrNotInit, ret) << "received " << smi_amdgpu_get_status_string(ret, false);

  ret = amdsmi_init(AMDSMI_INIT_AMD_GPUS);
  ASSERT_EQ(ret, AMDSMI_STATUS_SUCCESS) << "received " << smi_amdgpu_get_status_string(ret, false);

  ret = amdsmi_gpu_read_counter(handle, &val);
  EXPECT_EQ(ret, AMDSMI_STATUS_INVAL) << "received " << smi_amdgpu_get_status_string(ret, false);
  ret = amdsmi_gpu_control_counter(handle, AMDSMI_CNTR_CMD_START, nullptr);
  EXPECT_EQ(ret, AMDSMI_STATUS_INVAL) << "received " << smi_amdgpu_get_status_string(ret, false);
  ret = amdsmi_gpu_destroy_counter(handle);
  EXPECT_EQ(ret, AMDSMI_STATUS_INVAL) << "received " << smi_amdgpu_get_status_string(ret, false);
}

void TestPerfCntrReadWrite::Run(void) {
  TestBase::Run();
  PRINT_VERBOSITY();
  if (setup_failed_) {
    std::cout << "** SetUp Failed for this test. Skipping.**" << std::endl;
    return;
  }

  for (uint32_t dv_ind = 0; dv_ind < num_monitor_devs(); ++dv_ind) {
    amdsmi_processor_handle dev_handle = processor_handles_[dv_ind];
    PrintDeviceHeader(dev_handle);
    testDestroyedHandle(dev_handle);
    testConcurrentDestroy(dev_handle);
    testUseRacingDestroy(dev_handle);
    try {
      testEventsIndividually(dev_handle);
      testEventsSimultaneously(dev_handle);
    } catch (amdsmi_status_t r) {
      switch (r) {
        case AMDSMI_STATUS_NOT_SUPPORTED:
          std::cout << "The performance counter event tried is not "
                       "supported for this device"
                    << std::endl;
          break;

        default:
          FAIL() << "Unexpected exception caught with amdsmi "
                    "return value of "
                 << r;
      }
    } catch (...) {
      FAIL() << "Unexpected exception caught";
    }
  }
  // Last: the re-init inside leaves processor_handles_ stale.
  if (num_monitor_devs() > 0) {
    testHandleAfterShutdown(processor_handles_[0]);
  }
}

static void ShutDownAtExit() { amdsmi_shut_down(); }

// amdsmi_shut_down() may run from an atexit handler registered before the first counter call,
// so after the static objects created by that call are destroyed. A counter still open must not
// crash it. A regression is a use-after-free that a plain build may not catch; ASan or glibc's
// malloc checking (libc_malloc_debug.so.0 with GLIBC_TUNABLES=glibc.malloc.check=3) does.
TEST(GpuFunctionalReadWrite, PerfCntrShutDownAtExit) {
  if (std::getenv("AMDSMI_NON_PRIVILEGED")) GTEST_SKIP() << "Skipped in non-privileged mode";
  if (!amd::smi::is_sudo_user()) GTEST_SKIP() << "Invalid permission - Must run as super user";

  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      {
        if (amdsmi_init(AMDSMI_INIT_AMD_GPUS) != AMDSMI_STATUS_SUCCESS) std::exit(2);
        std::atexit(ShutDownAtExit);
        uint32_t count = 1;
        amdsmi_socket_handle socket;
        amdsmi_processor_handle processor;
        amdsmi_event_handle_t handle;
        if (amdsmi_get_socket_handles(&count, &socket) != AMDSMI_STATUS_SUCCESS ||
            amdsmi_get_processor_handles(socket, &count, &processor) != AMDSMI_STATUS_SUCCESS ||
            amdsmi_gpu_create_counter(processor, AMDSMI_EVNT_XGMI_0_NOP_TX, &handle) !=
                AMDSMI_STATUS_SUCCESS) {
          std::exit(3);
        }
        std::exit(0);
      },
      ::testing::ExitedWithCode(0), "");
}
