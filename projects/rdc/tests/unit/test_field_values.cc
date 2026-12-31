/*
Copyright (c) 2026 - present Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

// The values RdcMetricFetcherImpl reads from the fake AMD SMI (tests/fake_amdsmi), their
// statuses, the event counters it starts and releases, which RdcSmiLib watches, the
// records RdcTelemetryModule makes
// and the instance profiles RdcPartitionImpl reads.
// The fake reads its RDC_FAKE_* knobs once per process, at the first amdsmi_init(),
// so each case runs in a child process with its own knobs.

#include <gtest/gtest.h>
#include <stdlib.h>
#include <sys/capability.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "common/rdc_capabilities.h"
#include "rdc/rdc.h"
#include "rdc_lib/impl/RdcMetricFetcherImpl.h"
#include "rdc_lib/impl/RdcPartitionImpl.h"
#include "rdc_lib/impl/RdcSmiLib.h"
#include "rdc_lib/impl/RdcTelemetryModule.h"
#include "rdc_lib/impl/SmiUtils.h"

extern char** environ;

// ModifyCapability() (common/rdc_capabilities.cc, compiled into this test) calls libcap's
// cap_set_proc() through this wrapper (the test links with --wrap=cap_set_proc). With
// g_fail_drop set, it fails the next call that clears CAP_DAC_OVERRIDE from the effective
// set, as a failed drop of the capability would.
extern "C" int __real_cap_set_proc(cap_t caps);
static bool g_fail_drop = false;
extern "C" int __wrap_cap_set_proc(cap_t caps) {
  cap_flag_value_t effective = CAP_SET;
  if (g_fail_drop && cap_get_flag(caps, CAP_DAC_OVERRIDE, CAP_EFFECTIVE, &effective) == 0 &&
      effective == CAP_CLEAR) {
    g_fail_drop = false;
    errno = EPERM;
    return -1;
  }
  return __real_cap_set_proc(caps);
}

namespace {

using amd::rdc::RdcMetricFetcherImpl;
using Knobs = std::vector<std::pair<std::string, std::string>>;

// GPU 0's readings in the fake.
struct Gpu0 {
#define FAKE_VALUE(name, base, step, modulo) static constexpr int64_t name = base;
#include "fake_values.inc"
#undef FAKE_VALUE
};

constexpr int64_t kHzPerMHz = 1000000;

// The knobs the fake reads, except RDC_FAKE_LOG, RDC_FAKE_ARM and RDC_FAKE_EVENT_HOLD,
// which name files: a test has no reason to point the fake at a file (with_armed_fake
// sets RDC_FAKE_ARM itself). A misspelled knob fails the test instead of being ignored.
constexpr const char* kKnobs[] = {
    "RDC_FAKE_COUNTER_RESET",
    "RDC_FAKE_CPER_AFID",
    "RDC_FAKE_CPER_BYTES",
    "RDC_FAKE_CPER_COUNT",
    "RDC_FAKE_CPER_LENGTH",
    "RDC_FAKE_DELAY_MS",
    "RDC_FAKE_EVENTS",
    "RDC_FAKE_EVENT_MASKS",
    "RDC_FAKE_EVENT_WAIT_MS",
    "RDC_FAKE_FAIL",
    "RDC_FAKE_FAIL_ONCE",
    "RDC_FAKE_GFXCLK_HOLES",
    "RDC_FAKE_GFXCLKS",
    "RDC_FAKE_GPUS",
    "RDC_FAKE_HIVES",
    "RDC_FAKE_LISTED",
    "RDC_FAKE_LONG_STRINGS",
    "RDC_FAKE_NUM_FREQ",
    "RDC_FAKE_PARTITIONS",
    "RDC_FAKE_POISON",
    "RDC_FAKE_PROCS",
    "RDC_FAKE_PROCS_GROW",
    "RDC_FAKE_SENTINEL",
    "RDC_FAKE_UNFILLED",
    "RDC_FAKE_VERSION_BUILD_NULL",
    "RDC_FAKE_LISTED_FROM",
    "RDC_FAKE_VCN_BUSY",
    "RDC_FAKE_XCC_BUSY",
    "RDC_FAKE_XCP_STATS",
};

bool is_knob(const std::string& name) {
  for (const char* knob : kKnobs) {
    if (name == knob) return true;
  }
  return false;
}

// Runs body with an AMD SMI session and a fetcher, in a child process whose fake
// has only these knobs, RDC_FAKE_ARM set to armed and RDC_FAKE_LOG set to log unless
// they are empty. The test fails unless the child exits 0; a failure of its own, not
// one the test had before, makes it exit 1.
void run_fake(const Knobs& knobs, const std::string& armed, const std::string& log,
              const std::function<void(RdcMetricFetcherImpl&)>& body) {
  for (const auto& knob : knobs) {
    ASSERT_TRUE(is_knob(knob.first))
        << "with_fake: not a fake knob (add it to kKnobs): " << knob.first;
  }
  const ::testing::TestResult& result =
      *::testing::UnitTest::GetInstance()->current_test_info()->result();
  const int parts_before = result.total_part_count();
  fflush(nullptr);
  const pid_t pid = fork();
  ASSERT_NE(pid, -1) << strerror(errno);
  if (pid == 0) {
    std::vector<std::string> inherited;
    for (char** e = environ; *e != nullptr; ++e) {
      if (strncmp(*e, "RDC_FAKE_", 9) == 0) inherited.emplace_back(*e, strcspn(*e, "="));
    }
    for (const auto& name : inherited) unsetenv(name.c_str());
    for (const auto& knob : knobs) setenv(knob.first.c_str(), knob.second.c_str(), 1);
    if (!armed.empty()) setenv("RDC_FAKE_ARM", armed.c_str(), 1);
    if (!log.empty()) setenv("RDC_FAKE_LOG", log.c_str(), 1);
    try {
      amd::rdc::SmiSession session;
      RdcMetricFetcherImpl fetcher;
      body(fetcher);
    } catch (const std::exception& e) {
      fprintf(stderr, "child threw: %s\n", e.what());
      fflush(nullptr);
      _exit(1);
    } catch (...) {
      fprintf(stderr, "child threw\n");
      fflush(nullptr);
      _exit(1);
    }
    bool failed = false;
    for (int i = parts_before; i < result.total_part_count(); ++i) {
      failed = failed || result.GetTestPartResult(i).failed();
    }
    fflush(nullptr);
    _exit(failed ? 1 : 0);
  }
  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid) << strerror(errno);
  EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << "child wait status " << status;
}

void with_fake(const Knobs& knobs, const std::function<void(RdcMetricFetcherImpl&)>& body) {
  run_fake(knobs, "", "", body);
}

// with_fake, but the fake also logs its calls to the file log (RDC_FAKE_LOG; see calls()).
void with_logged_fake(const std::string& log, const Knobs& knobs,
                      const std::function<void(RdcMetricFetcherImpl&)>& body) {
  run_fake(knobs, "", log, body);
}

// with_fake, but the fake applies its rules only once body calls arm(): RDC_FAKE_ARM
// names a file unique to this process and test, which arm() creates. Given a log, the
// fake also logs its calls to that file, as in with_logged_fake.
void with_armed_fake(
    const std::string& name, const Knobs& knobs,
    const std::function<void(RdcMetricFetcherImpl&, const std::function<void()>& arm)>& body,
    const std::string& log = "") {
  const std::string armed =
      ::testing::TempDir() + "rdc_field_status_" + name + "_" + std::to_string(getpid());
  unlink(armed.c_str());
  run_fake(knobs, armed, log, [&armed, &body](RdcMetricFetcherImpl& fetcher) {
    body(fetcher, [&armed] { std::ofstream(armed) << "armed\n"; });
  });
  unlink(armed.c_str());
}

// A link whose target names a PID namespace, as /proc/self/ns/pid does: by default the host's,
// whatever namespace the test runs in.
std::string pid_namespace_link(const std::string& name, const char* target = "pid:[4026531836]") {
  const std::string link =
      ::testing::TempDir() + "rdc_pid_ns_" + name + "_" + std::to_string(getpid());
  unlink(link.c_str());
  EXPECT_EQ(symlink(target, link.c_str()), 0) << strerror(errno);
  return link;
}

// The calling thread's ID, from /proc/thread-self ("<process>/task/<thread>").
uint32_t thread_id() {
  char target[64] = {};
  if (readlink("/proc/thread-self", target, sizeof(target) - 1) <= 0) {
    return 0;
  }
  const char* slash = strrchr(target, '/');
  return slash == nullptr ? 0 : static_cast<uint32_t>(strtoul(slash + 1, nullptr, 10));
}

// What a caller's stack can hold before the fetch.
rdc_field_value dirty_value() {
  rdc_field_value value;
  memset(&value, 0xA5, sizeof(value));
  return value;
}

uint32_t partition(uint32_t gpu, uint32_t instance) {
  rdc_entity_info_t info = {};
  info.device_index = gpu;
  info.instance_index = instance;
  info.entity_role = RDC_DEVICE_ROLE_PARTITION_INSTANCE;
  info.device_type = RDC_DEVICE_TYPE_GPU;
  return rdc_get_entity_index_from_info(info);
}

// Larger than the frames of a fetch, the largest holding an amdsmi_gpu_metrics_t;
// well within the default 8 MB stack.
constexpr size_t kDirt = 1 << 20;
static_assert(sizeof(amdsmi_gpu_metrics_t) * 4 < kDirt, "dirty_stack() covers a fetch's frames");

// Fills the stack below the caller's frame with byte, where the frames of the
// caller's next call go. Not instrumented by AddressSanitizer, which would put a
// redzone between the array and the top of the frame, and so leave the top of the
// next frame clean.
__attribute__((noinline, no_sanitize_address)) void dirty_stack(unsigned char byte) {
  unsigned char dirt[kDirt];
  memset(dirt, byte, sizeof(dirt));
  asm volatile("" : : "r"(dirt) : "memory");
}

// Whether an uninitialized local, in a frame instrumented like the fetcher's,
// shows the byte of dirty_stack(): if not, this build places frames differently,
// and a check after dirty_stack() proves nothing. It reads uninitialized memory on
// purpose, which MemorySanitizer would report.
__attribute__((noinline)) bool shows_dirt(unsigned char byte) {
  unsigned char local[4096];
  asm volatile("" : : "r"(local) : "memory");
  return local[0] == byte && local[sizeof(local) - 1] == byte;
}

amdsmi_processor_handle handle_of(uint32_t index) {
  amdsmi_processor_handle handle = nullptr;
  EXPECT_EQ(amd::rdc::get_processor_handle_from_id(index, &handle), AMDSMI_STATUS_SUCCESS);
  return handle;
}

// The numbers of a list such as an RDC_FAKE_XCC_BUSY value: "1,2,3".
std::vector<int64_t> numbers(const std::string& list) {
  std::vector<int64_t> out;
  size_t pos = 0;
  while (pos <= list.size()) {
    size_t end = list.find(',', pos);
    if (end == std::string::npos) end = list.size();
    out.push_back(std::stoll(list.substr(pos, end - pos)));
    pos = end + 1;
  }
  return out;
}

// What fetch_smi_field() reads for an integer field: the value's status and value. A read that
// fails leaves the value 0.
struct Read {
  int status;
  int64_t value;
  bool operator==(const Read& other) const {
    return status == other.status && value == other.value;
  }
};

std::ostream& operator<<(std::ostream& os, const Read& read) {
  return os << "{status " << read.status << ", value " << read.value << "}";
}

Read value_of(int64_t value) { return {RDC_ST_OK, value}; }

Read none(rdc_status_t status) { return {static_cast<int>(status), 0}; }

Read read_field(RdcMetricFetcherImpl& fetcher, uint32_t index, rdc_field_t field) {
  rdc_field_value value = dirty_value();
  const rdc_status_t status = fetcher.fetch_smi_field(index, field, &value);
  EXPECT_EQ(status == RDC_ST_OK, value.status == RDC_ST_OK) << "field " << field;
  EXPECT_EQ(value.type, INTEGER) << "field " << field;
  return {value.status, value.value.l_int};
}

// A fetch that fails leaves a defined value: the field, an integer 0 and a status
// that is not success. One that returns before reading has no timestamp.
TEST(FieldValues, AFailedFetchLeavesADefinedValue) {
  with_fake({}, [](RdcMetricFetcherImpl& fetcher) {
    const struct {
      uint32_t index;
      rdc_field_t field;
      bool read;
    } cases[] = {
        {100, RDC_FI_GPU_CLOCK, false},              // no such GPU
        {0, static_cast<rdc_field_t>(9999), false},  // no such field
        {0, RDC_FI_GPU_MM_ENC_UTIL, true},           // RDC reports it not supported
    };
    for (const auto& c : cases) {
      SCOPED_TRACE("field " + std::to_string(c.field) + " of " + std::to_string(c.index));
      rdc_field_value value = dirty_value();
      EXPECT_NE(fetcher.fetch_smi_field(c.index, c.field, &value), RDC_ST_OK);
      EXPECT_EQ(value.field_id, c.field);
      EXPECT_NE(value.status, static_cast<int>(RDC_ST_OK));
      EXPECT_EQ(value.type, INTEGER);
      EXPECT_EQ(value.value.l_int, 0);
      if (c.read) {
        EXPECT_NE(value.ts, 0u);
      } else {
        EXPECT_EQ(value.ts, 0u);
      }
    }
  });
}

// RDC_HEALTH_EEPROM_CONFIG_VALID: 1 when AMD SMI validates the EEPROM, 0 when it finds it
// corrupted; any other error fails the read. (amd-smi does not implement the check yet: it
// reports AMDSMI_STATUS_NOT_SUPPORTED.)
TEST(FieldValues, EepromValidityIsOneOrZero) {
  with_fake({}, [](RdcMetricFetcherImpl& fetcher) {
    rdc_field_value value = dirty_value();
    EXPECT_EQ(fetcher.fetch_smi_field(0, RDC_HEALTH_EEPROM_CONFIG_VALID, &value), RDC_ST_OK);
    EXPECT_EQ(value.type, INTEGER);
    EXPECT_EQ(value.value.l_int, 1);
  });
  const std::string corrupted = std::to_string(AMDSMI_STATUS_CORRUPTED_EEPROM);
  with_fake({{"RDC_FAKE_FAIL", "amdsmi_gpu_validate_ras_eeprom=" + corrupted}},
            [](RdcMetricFetcherImpl& fetcher) {
              rdc_field_value value = dirty_value();
              EXPECT_EQ(fetcher.fetch_smi_field(0, RDC_HEALTH_EEPROM_CONFIG_VALID, &value),
                        RDC_ST_OK);
              EXPECT_EQ(value.status, static_cast<int>(RDC_ST_OK));
              EXPECT_EQ(value.type, INTEGER);
              EXPECT_EQ(value.value.l_int, 0);
            });
  with_fake({{"RDC_FAKE_FAIL", "amdsmi_gpu_validate_ras_eeprom=AMDSMI_STATUS_NOT_SUPPORTED"}},
            [](RdcMetricFetcherImpl& fetcher) {
              rdc_field_value value = dirty_value();
              EXPECT_NE(fetcher.fetch_smi_field(0, RDC_HEALTH_EEPROM_CONFIG_VALID, &value),
                        RDC_ST_OK);
              EXPECT_NE(value.status, static_cast<int>(RDC_ST_OK));
              EXPECT_EQ(value.type, INTEGER);
              EXPECT_EQ(value.value.l_int, 0);
            });
}

// A name that fills AMD SMI's buffer, with no NUL, is cut to fit and terminated.
TEST(FieldValues, ANameFillingItsBufferIsCutToFit) {
  with_fake({{"RDC_FAKE_LONG_STRINGS", "1"}}, [](RdcMetricFetcherImpl& fetcher) {
    amdsmi_asic_info_t info = {};
    ASSERT_EQ(amdsmi_get_gpu_asic_info(handle_of(0), &info), AMDSMI_STATUS_SUCCESS);
    ASSERT_EQ(memchr(info.market_name, '\0', sizeof(info.market_name)), nullptr);
    ASSERT_EQ(memchr(info.asic_serial, '\0', sizeof(info.asic_serial)), nullptr);
    for (const auto& name : {std::make_pair(RDC_FI_DEV_NAME, info.market_name[0]),
                             std::make_pair(RDC_FI_UUID, info.asic_serial[0])}) {
      SCOPED_TRACE("field " + std::to_string(name.first));
      rdc_field_value value = dirty_value();
      ASSERT_EQ(fetcher.fetch_smi_field(0, name.first, &value), RDC_ST_OK);
      EXPECT_EQ(value.type, STRING);
      EXPECT_EQ(std::string(value.value.str, strnlen(value.value.str, sizeof(value.value.str))),
                std::string(RDC_MAX_STR_LENGTH - 1, name.second));
    }
  });
}

// amd-smi reports a GPU without an OAM ID, such as a partition other than the first of its
// GPU, with an oam_id of UINT32_MAX: RDC_FI_OAM_ID has no value then, rather than 4294967295.
TEST(FieldValues, AGpuWithoutAnOamIdHasNone) {
  with_fake({{"RDC_FAKE_SENTINEL", "amdsmi_get_gpu_asic_info@1"}},
            [](RdcMetricFetcherImpl& fetcher) {
              rdc_field_value value = dirty_value();
              ASSERT_EQ(fetcher.fetch_smi_field(2, RDC_FI_OAM_ID, &value), RDC_ST_OK);
              EXPECT_EQ(value.value.l_int, 2);
              value = dirty_value();
              EXPECT_NE(fetcher.fetch_smi_field(1, RDC_FI_OAM_ID, &value), RDC_ST_OK);
              EXPECT_EQ(value.status, RDC_ST_NOT_SUPPORTED);
              EXPECT_EQ(value.value.l_int, 0);  // not 4294967295
            });
}

// amd-smi reports a device ID, a compute unit count or a graphics version that it cannot
// read at its maximum: the field has no value then. RDC_FI_DEV_ID reported 2^64 - 1.
TEST(FieldValues, AnAsicValueThatAmdSmiCannotReadHasNone) {
  with_fake({{"RDC_FAKE_SENTINEL", "amdsmi_get_gpu_asic_info@1"}},
            [](RdcMetricFetcherImpl& fetcher) {
              for (rdc_field_t field :
                   {RDC_FI_DEV_ID, RDC_FI_NUM_OF_COMPUTE_UNITS, RDC_FI_TARGET_GRAPHICS_VERSION}) {
                SCOPED_TRACE("field " + std::to_string(field));
                rdc_field_value value = dirty_value();
                ASSERT_EQ(fetcher.fetch_smi_field(2, field, &value), RDC_ST_OK);
                EXPECT_NE(value.value.l_int, 0);
                value = dirty_value();
                EXPECT_NE(fetcher.fetch_smi_field(1, field, &value), RDC_ST_OK);
                EXPECT_EQ(value.status, RDC_ST_NOT_SUPPORTED);
                EXPECT_EQ(value.value.l_int, 0);
              }
            });
}

// When its profile cannot be read, a GPU counts as one partition: a partition
// past that has no clock, rather than one read past the valid clocks.
TEST(FieldValues, APartitionPastThePartitionCountHasNoClock) {
  with_fake(
      {{"RDC_FAKE_GPUS", "1"},
       {"RDC_FAKE_PARTITIONS", "4"},
       {"RDC_FAKE_FAIL",
        "amdsmi_get_gpu_accelerator_partition_profile=AMDSMI_STATUS_NOT_SUPPORTED"}},
      [](RdcMetricFetcherImpl& fetcher) {
        uint16_t count = 0;
        ASSERT_EQ(amd::rdc::get_num_partition(partition(0, 3), &count), AMDSMI_STATUS_SUCCESS);
        ASSERT_EQ(count, 1);
        rdc_field_value value = dirty_value();
        EXPECT_NE(fetcher.fetch_smi_field(partition(0, 3), RDC_FI_GPU_CLOCK, &value), RDC_ST_OK);
        EXPECT_NE(value.status, static_cast<int>(RDC_ST_OK));
        value = dirty_value();
        ASSERT_EQ(fetcher.fetch_smi_field(partition(0, 0), RDC_FI_GPU_CLOCK, &value), RDC_ST_OK);
        EXPECT_EQ(value.value.l_int, Gpu0::GFX_CLK_MHZ * kHzPerMHz);
      });
}

// amd-smi reports a value it cannot read as the largest value of the field: UINT32_MAX for
// the fields it copies from the driver's 32-bit ones, such as the activity accumulators.
// RDC reported 4294967295, or -1 for the 64-bit ones.
TEST(FieldValues, AValueThatAmdSmiCannotReadHasNone) {
  with_fake({{"RDC_FAKE_SENTINEL",
              "amdsmi_get_gpu_metrics_info@1,amdsmi_get_gpu_vram_info@1,amdsmi_get_pcie_info@1"}},
            [](RdcMetricFetcherImpl& fetcher) {
              for (rdc_field_t field :
                   {RDC_FI_GFX_ACTIVITY_ACC, RDC_FI_MEM_ACTIVITY_ACC, RDC_FI_ACCUMULATION_COUNTER,
                    RDC_FI_PCIE_NAK_SENT_COUNT_ACC, RDC_FI_PCIE_NAK_RCVD_COUNT_ACC,
                    RDC_FI_PCIE_LC_PERF_OTHER_END_RECOVERY, RDC_FI_GPU_MEMORY_MAX_BANDWIDTH,
                    RDC_HEALTH_PCIE_REPLAY_COUNT}) {
                SCOPED_TRACE("field " + std::to_string(field));
                rdc_field_value value = dirty_value();
                EXPECT_EQ(fetcher.fetch_smi_field(0, field, &value), RDC_ST_OK);
                value = dirty_value();
                EXPECT_NE(fetcher.fetch_smi_field(1, field, &value), RDC_ST_OK);
                EXPECT_EQ(value.status, RDC_ST_NOT_SUPPORTED);
                EXPECT_EQ(value.value.l_int, 0);
              }
            });
}

// The current memory bandwidth is activity times the maximum bandwidth: with a maximum that
// amd-smi cannot read (UINT64_MAX), RDC reported activity times 2^64 - 1.
TEST(FieldValues, ACurrentBandwidthWithoutAMaximumHasNone) {
  with_fake(
      {{"RDC_FAKE_SENTINEL", "amdsmi_get_gpu_vram_info@1"}}, [](RdcMetricFetcherImpl& fetcher) {
        rdc_field_value value = dirty_value();
        EXPECT_EQ(fetcher.fetch_smi_field(0, RDC_FI_GPU_MEMORY_CUR_BANDWIDTH, &value), RDC_ST_OK);
        value = dirty_value();
        EXPECT_NE(fetcher.fetch_smi_field(1, RDC_FI_GPU_MEMORY_CUR_BANDWIDTH, &value), RDC_ST_OK);
        EXPECT_EQ(value.status, RDC_ST_NOT_SUPPORTED);
        EXPECT_EQ(value.value.l_int, 0);
      });
}

// RDC_HEALTH_PCIE_REPLAY_COUNT is the field of the PCIe health component. A GPU that does not
// report a replay count, such as an AMD Instinct MI210, gets UINT64_MAX from amd-smi, which RDC
// returned as -1 with RDC_ST_OK. The read now fails and the value's status says the GPU does
// not support the field, which a health watch can tell apart from a failed read.
TEST(FieldValues, APcieReplayCountThatAmdSmiCannotReadIsNotSupported) {
  with_fake({{"RDC_FAKE_SENTINEL", "amdsmi_get_pcie_info@1"}}, [](RdcMetricFetcherImpl& fetcher) {
    rdc_field_value value = dirty_value();
    ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_HEALTH_PCIE_REPLAY_COUNT, &value), RDC_ST_OK);
    EXPECT_EQ(value.status, RDC_ST_OK);
    EXPECT_EQ(value.type, INTEGER);
    EXPECT_GE(value.value.l_int, 0);
    value = dirty_value();
    EXPECT_EQ(fetcher.fetch_smi_field(1, RDC_HEALTH_PCIE_REPLAY_COUNT, &value), RDC_ST_SMI_ERROR);
    EXPECT_EQ(value.status, RDC_ST_NOT_SUPPORTED);
    EXPECT_EQ(value.value.l_int, 0);
  });
}

// With as many valid clocks as partitions, each partition reads a valid clock, not
// the reading in its own slot.
TEST(FieldValues, PartitionClocksSkipUnavailableReadings) {
  with_fake({{"RDC_FAKE_GPUS", "1"}, {"RDC_FAKE_PARTITIONS", "4"}, {"RDC_FAKE_GFXCLK_HOLES", "4"}},
            [](RdcMetricFetcherImpl& fetcher) {
              amdsmi_gpu_metrics_t metrics = {};
              ASSERT_EQ(amdsmi_get_gpu_metrics_info(handle_of(partition(0, 0)), &metrics),
                        AMDSMI_STATUS_SUCCESS);
              for (uint32_t i = 0; i < AMDSMI_MAX_NUM_GFX_CLKS; ++i) {
                ASSERT_EQ(metrics.current_gfxclks[i], i < 4 ? UINT16_MAX : Gpu0::GFX_CLK_MHZ) << i;
              }
              for (uint32_t p = 0; p < 4; ++p) {
                SCOPED_TRACE("partition " + std::to_string(p));
                rdc_field_value value = dirty_value();
                ASSERT_EQ(fetcher.fetch_smi_field(partition(0, p), RDC_FI_GPU_CLOCK, &value),
                          RDC_ST_OK);
                EXPECT_EQ(value.value.l_int, Gpu0::GFX_CLK_MHZ * kHzPerMHz);
              }
            });
}

// A partition averages its share of the GPU's clock readings, in order: with 8 readings
// and 2 partitions, 4 each; with 3 partitions, 2 each, and the 2 left over count for none.
TEST(FieldValues, PartitionClocksAverageTheirShare) {
  const char* clocks = "1000,1010,1020,1030,1100,1110,1120,1130";
  const std::vector<std::pair<const char*, std::vector<int64_t>>> splits = {
      {"2", {1015, 1115}}, {"3", {1005, 1025, 1105}}};
  for (const auto& split : splits) {
    SCOPED_TRACE(std::string(split.first) + " partitions");
    with_fake({{"RDC_FAKE_GPUS", "1"},
               {"RDC_FAKE_PARTITIONS", split.first},
               {"RDC_FAKE_GFXCLKS", clocks}},
              [&split](RdcMetricFetcherImpl& fetcher) {
                for (uint32_t p = 0; p < split.second.size(); ++p) {
                  SCOPED_TRACE("partition " + std::to_string(p));
                  rdc_field_value value = dirty_value();
                  ASSERT_EQ(fetcher.fetch_smi_field(partition(0, p), RDC_FI_GPU_CLOCK, &value),
                            RDC_ST_OK);
                  EXPECT_EQ(value.value.l_int, split.second[p] * kHzPerMHz);
                }
              });
  }
}

// A reading of 0 MHz counts like any other: only UINT16_MAX marks a clock that is not there.
TEST(FieldValues, APartitionClockReadingOfZeroCounts) {
  with_fake({{"RDC_FAKE_GPUS", "1"},
             {"RDC_FAKE_PARTITIONS", "2"},
             {"RDC_FAKE_GFXCLKS", "0,0,1020,1030,1100,1110,1120,1130"}},
            [](RdcMetricFetcherImpl& fetcher) {
              const int64_t expected[] = {(0 + 0 + 1020 + 1030) / 4, 1115};
              for (uint32_t p = 0; p < 2; ++p) {
                SCOPED_TRACE("partition " + std::to_string(p));
                rdc_field_value value = dirty_value();
                ASSERT_EQ(fetcher.fetch_smi_field(partition(0, p), RDC_FI_GPU_CLOCK, &value),
                          RDC_ST_OK);
                EXPECT_EQ(value.value.l_int, expected[p] * kHzPerMHz);
              }
            });
}

// A GPU listed as one partition of a split GPU reports its partition's own GFX activity: the
// mean busy of the XCCs its partition metrics report, not amdsmi_get_gpu_activity()'s, which in
// the fake is the whole GPU's on each partition. The loads are those of the hardware check: none,
// on partition 0, on partition 1, and on both.
TEST(FieldValues, AListedPartitionReportsItsOwnUtilization) {
  struct Load {
    const char* xcc_busy;  // the GPU's 8 XCCs, 4 for each partition
    int64_t util[2];       // GPU 0 (partition 0) and GPU 1 (partition 1)
  };
  const Load loads[] = {{"0,0,0,0,0,0,0,0", {0, 0}},
                        {"100,100,100,100,0,0,0,0", {100, 0}},
                        {"0,0,0,0,100,100,100,100", {0, 100}},
                        {"100,100,100,100,100,100,100,100", {100, 100}}};
  for (const Load& load : loads) {
    SCOPED_TRACE(load.xcc_busy);
    with_fake({{"RDC_FAKE_GPUS", "1"},
               {"RDC_FAKE_PARTITIONS", "2"},
               {"RDC_FAKE_XCC_BUSY", load.xcc_busy}},
              [&load](RdcMetricFetcherImpl& fetcher) {
                for (uint32_t gpu : {0u, 1u}) {
                  SCOPED_TRACE("GPU " + std::to_string(gpu));
                  amdsmi_gpu_metrics_t metrics = {};
                  ASSERT_EQ(amdsmi_get_gpu_partition_metrics_info(handle_of(gpu), &metrics),
                            AMDSMI_STATUS_SUCCESS);
                  ASSERT_EQ(metrics.xcp_stats[0].gfx_busy_inst[3], load.util[gpu]);
                  ASSERT_EQ(metrics.xcp_stats[0].gfx_busy_inst[4], UINT32_MAX);
                  amdsmi_engine_usage_t usage = {};
                  ASSERT_EQ(amdsmi_get_gpu_activity(handle_of(gpu), &usage), AMDSMI_STATUS_SUCCESS);
                  ASSERT_EQ(usage.gfx_activity, Gpu0::GFX_ACTIVITY_PCT);
                  rdc_field_value value = dirty_value();
                  ASSERT_EQ(fetcher.fetch_smi_field(gpu, RDC_FI_GPU_UTIL, &value), RDC_ST_OK);
                  EXPECT_EQ(value.status, RDC_ST_OK);
                  EXPECT_EQ(value.type, INTEGER);
                  EXPECT_EQ(value.value.l_int, load.util[gpu]);
                }
              });
  }
}

// The mean is rounded, and only XCCs with a reading count: amd-smi reports one without as
// UINT32_MAX.
TEST(FieldValues, AListedPartitionsUtilizationIsTheRoundedMeanOfItsXccReadings) {
  with_fake({{"RDC_FAKE_GPUS", "1"},
             {"RDC_FAKE_PARTITIONS", "2"},
             {"RDC_FAKE_XCC_BUSY", "40,41,4294967295,4294967295,33,34,34,4294967295"}},
            [](RdcMetricFetcherImpl& fetcher) {
              const int64_t expected[] = {41, 34};  // 40.5 and 33.67
              for (uint32_t gpu : {0u, 1u}) {
                rdc_field_value value = dirty_value();
                ASSERT_EQ(fetcher.fetch_smi_field(gpu, RDC_FI_GPU_UTIL, &value), RDC_ST_OK);
                EXPECT_EQ(value.value.l_int, expected[gpu]) << "GPU " << gpu;
              }
            });
}

// A busy value above 100 is not a reading either, whatever it is: AMD SMI's Python API shows it
// as N/A. A partition whose XCCs report only such values has no utilization.
TEST(FieldValues, AListedPartitionsUtilizationCountsOnlyBusyValuesUpTo100) {
  with_fake({{"RDC_FAKE_GPUS", "1"},
             {"RDC_FAKE_PARTITIONS", "2"},
             {"RDC_FAKE_XCC_BUSY", "100,0,101,4294967294,101,200,65535,4294967294"}},
            [](RdcMetricFetcherImpl& fetcher) {
              rdc_field_value value = dirty_value();
              ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_FI_GPU_UTIL, &value), RDC_ST_OK);
              EXPECT_EQ(value.value.l_int, 50);  // 100 and 0
              value = dirty_value();
              EXPECT_NE(fetcher.fetch_smi_field(1, RDC_FI_GPU_UTIL, &value), RDC_ST_OK);
              EXPECT_EQ(value.status, RDC_ST_NO_DATA);
              EXPECT_EQ(value.value.l_int, 0);
            });
}

// A GPU that is not split, in SPX or not partitionable at all, reports
// amdsmi_get_gpu_activity()'s GFX activity, as before, whatever its partition metrics say, also
// when AMD SMI cannot read its KFD partition ID.
TEST(FieldValues, AnUnsplitGpuReportsItsGfxActivity) {
  const std::string busy = "100,100,100,100,100,100,100,100";
  const struct {
    const char* what;
    Knobs knobs;
    amdsmi_status_t partition_metrics;  // what the fake's partition metrics read returns
    uint32_t partition_id;              // the KFD partition ID the fake reports
  } cases[] = {
      {"SPX",
       {{"RDC_FAKE_GPUS", "2"}, {"RDC_FAKE_PARTITIONS", "1"}, {"RDC_FAKE_XCC_BUSY", busy}},
       AMDSMI_STATUS_SUCCESS,
       0},
      {"not partitionable",
       {{"RDC_FAKE_GPUS", "2"}, {"RDC_FAKE_XCC_BUSY", busy}},
       AMDSMI_STATUS_NOT_SUPPORTED,
       0},
      {"SPX, KFD partition ID not available",
       {{"RDC_FAKE_GPUS", "2"},
        {"RDC_FAKE_PARTITIONS", "1"},
        {"RDC_FAKE_XCC_BUSY", busy},
        {"RDC_FAKE_SENTINEL", "amdsmi_get_gpu_kfd_info"}},
       AMDSMI_STATUS_SUCCESS,
       UINT32_MAX},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.what);
    with_fake(c.knobs, [&c](RdcMetricFetcherImpl& fetcher) {
      amdsmi_gpu_metrics_t metrics = {};
      ASSERT_EQ(amdsmi_get_gpu_partition_metrics_info(handle_of(0), &metrics), c.partition_metrics);
      if (c.partition_metrics == AMDSMI_STATUS_SUCCESS) {
        ASSERT_EQ(metrics.xcp_stats[0].gfx_busy_inst[7], 100u);
      }
      for (uint32_t gpu : {0u, 1u}) {
        amdsmi_kfd_info_t kfd = {};
        ASSERT_EQ(amdsmi_get_gpu_kfd_info(handle_of(gpu), &kfd), AMDSMI_STATUS_SUCCESS);
        ASSERT_EQ(kfd.current_partition_id, c.partition_id);
        amdsmi_engine_usage_t usage = {};
        ASSERT_EQ(amdsmi_get_gpu_activity(handle_of(gpu), &usage), AMDSMI_STATUS_SUCCESS);
        ASSERT_NE(usage.gfx_activity, 100u);
        rdc_field_value value = dirty_value();
        ASSERT_EQ(fetcher.fetch_smi_field(gpu, RDC_FI_GPU_UTIL, &value), RDC_ST_OK);
        EXPECT_EQ(value.value.l_int, static_cast<int64_t>(usage.gfx_activity)) << "GPU " << gpu;
      }
    });
  }
}

// A partition instance (gS.P) reports its partition's own GFX and decoder activity: the rounded
// mean busy of the XCCs and of the decoders that its own partition metrics report. It read them
// from row P of the whole GPU's xcp_stats, which is partition P's only in gpu_metrics 1.8: from
// 1.9 on, row 0 holds every XCC and decoder of the GPU and the other rows none
// (RDC_FAKE_XCP_STATS=gpu), so partition 0 reported the whole GPU's mean and the others nothing.
// The loads are those of the hardware check in DPX (none, on partition 0, on partition 1, on
// both), one in CPX, where two partitions share a decoder, and one in SPX, whose one partition is
// the whole GPU.
TEST(FieldValues, APartitionInstanceReportsItsOwnActivity) {
  struct Load {
    const char* parts;
    const char* xcc_busy;       // the GPU's 8 XCCs, 8 / parts for each partition
    const char* vcn_busy;       // its 4 decoders, 4 / parts for each partition, at least one
    std::vector<int64_t> util;  // GPU_UTIL of g0.0, g0.1, ...
    std::vector<int64_t> dec;   // MM_DEC_UTIL
  };
  const Load loads[] = {
      {"2", "0,0,0,0,0,0,0,0", "0,0,0,0", {0, 0}, {0, 0}},
      {"2", "100,100,100,100,0,0,0,0", "30,30,0,0", {100, 0}, {30, 0}},
      {"2", "0,0,0,0,100,100,100,100", "0,0,30,30", {0, 100}, {0, 30}},
      {"2", "100,100,100,100,100,100,100,100", "30,30,30,30", {100, 100}, {30, 30}},
      {"8",
       "0,100,0,0,0,0,0,40",
       "0,0,0,30",
       {0, 100, 0, 0, 0, 0, 0, 40},
       {0, 0, 0, 0, 0, 0, 30, 30}},
      {"1", "100,100,100,100,0,0,0,0", "30,30,0,0", {50}, {15}},
  };
  for (const Load& load : loads) {
    SCOPED_TRACE(std::string(load.parts) + " partitions, XCCs " + load.xcc_busy + ", decoders " +
                 load.vcn_busy);
    with_fake({{"RDC_FAKE_GPUS", "1"},
               {"RDC_FAKE_PARTITIONS", load.parts},
               {"RDC_FAKE_XCP_STATS", "gpu"},
               {"RDC_FAKE_XCC_BUSY", load.xcc_busy},
               {"RDC_FAKE_VCN_BUSY", load.vcn_busy}},
              [&load](RdcMetricFetcherImpl& fetcher) {
                // The whole GPU's xcp_stats: every XCC and decoder in row 0, none in row 1.
                amdsmi_gpu_metrics_t gpu = {};
                ASSERT_EQ(amdsmi_get_gpu_metrics_info(handle_of(0), &gpu), AMDSMI_STATUS_SUCCESS);
                ASSERT_EQ(gpu.xcp_stats[0].gfx_busy_inst[7], numbers(load.xcc_busy)[7]);
                ASSERT_EQ(gpu.xcp_stats[0].vcn_busy[3], numbers(load.vcn_busy)[3]);
                ASSERT_EQ(gpu.xcp_stats[1].gfx_busy_inst[0], UINT32_MAX);
                ASSERT_EQ(gpu.xcp_stats[1].vcn_busy[0], UINT16_MAX);
                for (uint32_t p = 0; p < load.util.size(); ++p) {
                  SCOPED_TRACE("g0." + std::to_string(p));
                  EXPECT_EQ(read_field(fetcher, partition(0, p), RDC_FI_GPU_UTIL),
                            value_of(load.util[p]));
                  EXPECT_EQ(read_field(fetcher, partition(0, p), RDC_FI_GPU_MM_DEC_UTIL),
                            value_of(load.dec[p]));
                }
              });
  }
}

// The means are rounded, and only XCCs and decoders with a reading count: amd-smi reports one
// without as the maximum of its type, as for the slots past the partition's own.
TEST(FieldValues, APartitionInstancesActivityIsTheRoundedMeanOfItsReadings) {
  with_fake(
      {{"RDC_FAKE_GPUS", "1"},
       {"RDC_FAKE_PARTITIONS", "2"},
       {"RDC_FAKE_XCC_BUSY", "40,41,4294967295,4294967295,33,34,34,4294967295"},
       {"RDC_FAKE_VCN_BUSY", "40,65535,33,34"}},
      [](RdcMetricFetcherImpl& fetcher) {
        amdsmi_gpu_metrics_t own = {};
        ASSERT_EQ(amdsmi_get_gpu_partition_metrics_info(handle_of(0), &own), AMDSMI_STATUS_SUCCESS);
        ASSERT_EQ(own.xcp_stats[0].gfx_busy_inst[1], 41u);
        ASSERT_EQ(own.xcp_stats[0].gfx_busy_inst[2], UINT32_MAX);
        ASSERT_EQ(own.xcp_stats[0].gfx_busy_inst[4], UINT32_MAX);  // past its 4 XCCs
        ASSERT_EQ(own.xcp_stats[0].vcn_busy[1], UINT16_MAX);
        ASSERT_EQ(own.xcp_stats[0].vcn_busy[2], UINT16_MAX);  // past its 2 decoders

        const int64_t util[] = {41, 34};  // 40.5 and 33.67
        const int64_t dec[] = {40, 34};   // 40 and 33.5
        for (uint32_t p = 0; p < 2; ++p) {
          SCOPED_TRACE("g0." + std::to_string(p));
          EXPECT_EQ(read_field(fetcher, partition(0, p), RDC_FI_GPU_UTIL), value_of(util[p]));
          EXPECT_EQ(read_field(fetcher, partition(0, p), RDC_FI_GPU_MM_DEC_UTIL), value_of(dec[p]));
        }
      });
}

// A busy value above 100 is not a reading either, for an XCC or for a decoder: AMD SMI's Python
// API shows it as N/A. A partition whose XCCs, or decoders, report only such values has no value.
TEST(FieldValues, APartitionInstancesActivityCountsOnlyBusyValuesUpTo100) {
  with_fake(
      {{"RDC_FAKE_GPUS", "1"},
       {"RDC_FAKE_PARTITIONS", "2"},
       {"RDC_FAKE_XCC_BUSY", "100,0,101,4294967294,101,200,65535,4294967294"},
       {"RDC_FAKE_VCN_BUSY", "100,101,200,65534"}},
      [](RdcMetricFetcherImpl& fetcher) {
        EXPECT_EQ(read_field(fetcher, partition(0, 0), RDC_FI_GPU_UTIL), value_of(50));
        EXPECT_EQ(read_field(fetcher, partition(0, 0), RDC_FI_GPU_MM_DEC_UTIL), value_of(100));
        EXPECT_EQ(read_field(fetcher, partition(0, 1), RDC_FI_GPU_UTIL), none(RDC_ST_NO_DATA));
        EXPECT_EQ(read_field(fetcher, partition(0, 1), RDC_FI_GPU_MM_DEC_UTIL),
                  none(RDC_ST_NO_DATA));
      });
}

// A partition instance of a GPU without partition metrics, as with a driver that has none, reads
// its row of the whole GPU's xcp_stats, as before, where that row is its own: the mean of the busy
// values with a reading in row P, rounded down. In gpu_metrics 1.8 a split GPU has a row per
// partition (RDC_FAKE_XCP_STATS=partition). A GPU with one partition, in SPX or that cannot be
// partitioned, has it in row 0, which holds the whole GPU from gpu_metrics 1.9 on too.
TEST(FieldValues, APartitionInstanceWithoutPartitionMetricsReadsItsRowOfTheGpus) {
  const std::string xcc = "40,41,40,41,33,34,34,37";
  const std::string vcn = "40,41,33,36";
  const struct {
    const char* what;
    Knobs knobs;
    std::vector<int64_t> util;  // GPU_UTIL of g0.0, g0.1, ...
    std::vector<int64_t> dec;   // MM_DEC_UTIL
  } cases[] = {
      {"DPX, gpu_metrics 1.8",
       {{"RDC_FAKE_GPUS", "1"},
        {"RDC_FAKE_PARTITIONS", "2"},
        {"RDC_FAKE_XCP_STATS", "partition"},
        {"RDC_FAKE_XCC_BUSY", xcc},
        {"RDC_FAKE_VCN_BUSY", vcn},
        {"RDC_FAKE_FAIL", "amdsmi_get_gpu_partition_metrics_info=AMDSMI_STATUS_NOT_SUPPORTED"}},
       {40, 34},  // 40.5 and 34.5
       {40, 34}},
      {"SPX, gpu_metrics 1.9",
       {{"RDC_FAKE_GPUS", "1"},
        {"RDC_FAKE_PARTITIONS", "1"},
        {"RDC_FAKE_XCP_STATS", "gpu"},
        {"RDC_FAKE_XCC_BUSY", xcc},
        {"RDC_FAKE_VCN_BUSY", vcn},
        {"RDC_FAKE_FAIL", "amdsmi_get_gpu_partition_metrics_info=AMDSMI_STATUS_NOT_SUPPORTED"}},
       {37},  // 37.5
       {37}},
      {"not partitionable",
       {{"RDC_FAKE_GPUS", "1"},
        {"RDC_FAKE_XCP_STATS", "gpu"},
        {"RDC_FAKE_XCC_BUSY", xcc},
        {"RDC_FAKE_VCN_BUSY", vcn}},
       {37},  // 37.5
       {37}},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.what);
    with_fake(c.knobs, [&c](RdcMetricFetcherImpl& fetcher) {
      amdsmi_gpu_metrics_t metrics = {};
      ASSERT_EQ(amdsmi_get_gpu_partition_metrics_info(handle_of(partition(0, 0)), &metrics),
                AMDSMI_STATUS_NOT_SUPPORTED);
      // The row of the last partition has readings.
      ASSERT_EQ(amdsmi_get_gpu_metrics_info(handle_of(0), &metrics), AMDSMI_STATUS_SUCCESS);
      const size_t last = c.util.size() - 1;
      ASSERT_NE(metrics.xcp_stats[last].gfx_busy_inst[0], UINT32_MAX);
      ASSERT_NE(metrics.xcp_stats[last].vcn_busy[0], UINT16_MAX);
      for (uint32_t p = 0; p < c.util.size(); ++p) {
        SCOPED_TRACE("g0." + std::to_string(p));
        EXPECT_EQ(read_field(fetcher, partition(0, p), RDC_FI_GPU_UTIL), value_of(c.util[p]));
        EXPECT_EQ(read_field(fetcher, partition(0, p), RDC_FI_GPU_MM_DEC_UTIL), value_of(c.dec[p]));
      }
    });
  }
}

// A partition instance of a split GPU without partition metrics has no row of its own in the whole
// GPU's gpu_metrics 1.9 and later, which hold every XCC and decoder in row 0: no GPU_UTIL or
// GPU_MM_DEC_UTIL (not supported), never the whole GPU's in partition 0 and none in the others.
// The load is on partition 0, as in the hardware check.
TEST(FieldStatus, APartitionWithoutItsOwnMetricsOrRowHasNoActivity) {
  with_fake(
      {{"RDC_FAKE_GPUS", "1"},
       {"RDC_FAKE_PARTITIONS", "2"},
       {"RDC_FAKE_XCP_STATS", "gpu"},
       {"RDC_FAKE_XCC_BUSY", "100,100,100,100,0,0,0,0"},
       {"RDC_FAKE_VCN_BUSY", "30,30,0,0"},
       {"RDC_FAKE_FAIL", "amdsmi_get_gpu_partition_metrics_info=AMDSMI_STATUS_NOT_SUPPORTED"}},
      [](RdcMetricFetcherImpl& fetcher) {
        amdsmi_gpu_metrics_t metrics = {};
        ASSERT_EQ(amdsmi_get_gpu_partition_metrics_info(handle_of(partition(0, 1)), &metrics),
                  AMDSMI_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(amdsmi_get_gpu_metrics_info(handle_of(0), &metrics), AMDSMI_STATUS_SUCCESS);
        ASSERT_EQ(metrics.common_header.format_revision, 1u);
        ASSERT_EQ(metrics.common_header.content_revision, 9u);
        ASSERT_EQ(metrics.xcp_stats[0].gfx_busy_inst[0], 100u);
        ASSERT_EQ(metrics.xcp_stats[0].vcn_busy[0], 30u);
        for (uint32_t p = 0; p < 2; ++p) {
          SCOPED_TRACE("g0." + std::to_string(p));
          EXPECT_EQ(read_field(fetcher, partition(0, p), RDC_FI_GPU_UTIL),
                    none(RDC_ST_NOT_SUPPORTED));
          EXPECT_EQ(read_field(fetcher, partition(0, p), RDC_FI_GPU_MM_DEC_UTIL),
                    none(RDC_ST_NOT_SUPPORTED));
        }
      });
}

// A listed partition of a split GPU without partition metrics, as with a driver that has none,
// reads its row of the whole GPU's xcp_stats as its partition instance does where that row is its
// own (gpu_metrics 1.8), and none in gpu_metrics 1.9. Its place on its socket must be its KFD
// partition ID, the row's index: a listed partition that is not its GPU's partition of the same
// place (a container that lists only partition 1), or whose ID AMD SMI cannot read, reads none
// (not supported), and so does one whose row has no reading. The fake reports the XCCs past
// RDC_FAKE_XCC_BUSY as busy as their GPU's GFX activity, so the second GPU's rows differ.
TEST(FieldValues, AListedPartitionWithoutPartitionMetricsReadsItsOwnRow) {
  const std::string no_own = "amdsmi_get_gpu_partition_metrics_info=AMDSMI_STATUS_NOT_SUPPORTED";
  const Knobs no_metrics = {{"RDC_FAKE_PARTITIONS", "2"}, {"RDC_FAKE_FAIL", no_own}};
  const Knobs rows = {{"RDC_FAKE_XCP_STATS", "partition"}, {"RDC_FAKE_XCC_BUSY", "40,41,40,41"}};
  const int64_t gpu1 = Gpu0::GFX_ACTIVITY_PCT + 7;  // GPU 1's GFX activity in the fake
  const Read unsupported = none(RDC_ST_NOT_SUPPORTED);
  const struct {
    const char* what;
    Knobs knobs;                  // with no_metrics
    std::vector<Read> listed;     // GPU_UTIL of the listed GPUs 0, 1, ...
    std::vector<Read> instances;  // and of the partition instances of their slots
  } cases[] = {
      {"gpu_metrics 1.8, two GPUs",
       {{"RDC_FAKE_GPUS", "2"}},
       {value_of(40), value_of(Gpu0::GFX_ACTIVITY_PCT), value_of(40), value_of(gpu1)},
       {value_of(40), value_of(Gpu0::GFX_ACTIVITY_PCT), value_of(40), value_of(gpu1)}},
      {"gpu_metrics 1.9",
       {{"RDC_FAKE_GPUS", "1"}, {"RDC_FAKE_XCP_STATS", "gpu"}},
       {unsupported, unsupported},
       {unsupported, unsupported}},
      {"only partition 0 visible",
       {{"RDC_FAKE_GPUS", "1"}, {"RDC_FAKE_LISTED", "1"}, {"RDC_FAKE_LISTED_FROM", "0"}},
       {value_of(40)},
       {value_of(40)}},
      {"only partition 1 visible",
       {{"RDC_FAKE_GPUS", "1"}, {"RDC_FAKE_LISTED", "1"}, {"RDC_FAKE_LISTED_FROM", "1"}},
       {unsupported},
       {none(RDC_ST_UNKNOWN_ERROR)}},
      {"KFD partition ID not available",
       {{"RDC_FAKE_GPUS", "1"}, {"RDC_FAKE_SENTINEL", "amdsmi_get_gpu_kfd_info"}},
       {unsupported, unsupported},
       {value_of(40), value_of(Gpu0::GFX_ACTIVITY_PCT)}},
      {"KFD partition ID read fails",
       // The fake reads the last RDC_FAKE_FAIL set: no_metrics' rule and this one.
       {{"RDC_FAKE_GPUS", "1"}, {"RDC_FAKE_FAIL", no_own + ",amdsmi_get_gpu_kfd_info"}},
       {unsupported, unsupported},
       {value_of(40), value_of(Gpu0::GFX_ACTIVITY_PCT)}},
      {"a row without a reading",
       {{"RDC_FAKE_GPUS", "1"},
        {"RDC_FAKE_XCC_BUSY", "40,41,40,41,4294967295,4294967295,4294967295,4294967295"}},
       {value_of(40), unsupported},
       {value_of(40), none(RDC_ST_NO_DATA)}},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.what);
    Knobs knobs = no_metrics;
    knobs.insert(knobs.end(), rows.begin(), rows.end());
    knobs.insert(knobs.end(), c.knobs.begin(), c.knobs.end());
    with_fake(knobs, [&c](RdcMetricFetcherImpl& fetcher) {
      const std::shared_ptr<const amd::rdc::GpuHandleTable> table = amd::rdc::get_flat_gpu_table();
      ASSERT_EQ(table->size(), c.listed.size());
      amdsmi_gpu_metrics_t metrics = {};
      ASSERT_EQ(amdsmi_get_gpu_partition_metrics_info(handle_of(0), &metrics),
                AMDSMI_STATUS_NOT_SUPPORTED);
      for (uint32_t gpu = 0; gpu < c.listed.size(); ++gpu) {
        SCOPED_TRACE("GPU " + std::to_string(gpu));
        EXPECT_EQ(read_field(fetcher, gpu, RDC_FI_GPU_UTIL), c.listed[gpu]);
        const amd::rdc::GpuHandleEntry& slot = (*table)[gpu];
        EXPECT_EQ(
            read_field(fetcher, partition(slot.socket_index, slot.proc_index), RDC_FI_GPU_UTIL),
            c.instances[gpu]);
      }
    });
  }
}

// The GPUs rdc_device_get_all() lists read as before, whatever the whole GPU's xcp_stats hold: a
// listed partition of a split GPU its GPU_UTIL from its own partition metrics, an unsplit GPU
// from amdsmi_get_gpu_activity(), and both their MM_DEC_UTIL from amdsmi_get_utilization_count(),
// which the fake reports per GPU.
TEST(FieldValues, AListedGpuReadsItsActivityAsBefore) {
  const Knobs busy = {{"RDC_FAKE_XCP_STATS", "gpu"},
                      {"RDC_FAKE_XCC_BUSY", "100,100,100,100,60,60,60,60"},
                      {"RDC_FAKE_VCN_BUSY", "30,30,20,20"}};
  Knobs dpx = {{"RDC_FAKE_GPUS", "1"}, {"RDC_FAKE_PARTITIONS", "2"}};
  dpx.insert(dpx.end(), busy.begin(), busy.end());
  with_fake(dpx, [](RdcMetricFetcherImpl& fetcher) {
    const int64_t util[] = {100, 60};
    for (uint32_t gpu : {0u, 1u}) {
      SCOPED_TRACE("GPU " + std::to_string(gpu));
      EXPECT_EQ(read_field(fetcher, gpu, RDC_FI_GPU_UTIL), value_of(util[gpu]));
      EXPECT_EQ(read_field(fetcher, gpu, RDC_FI_GPU_MM_DEC_UTIL), value_of(Gpu0::VCN_ACTIVITY_PCT));
    }
  });
  Knobs spx = {{"RDC_FAKE_GPUS", "1"}, {"RDC_FAKE_PARTITIONS", "1"}};
  spx.insert(spx.end(), busy.begin(), busy.end());
  with_fake(spx, [](RdcMetricFetcherImpl& fetcher) {
    EXPECT_EQ(read_field(fetcher, 0, RDC_FI_GPU_UTIL), value_of(Gpu0::GFX_ACTIVITY_PCT));
    EXPECT_EQ(read_field(fetcher, 0, RDC_FI_GPU_MM_DEC_UTIL), value_of(Gpu0::VCN_ACTIVITY_PCT));
  });
}

// A GPU that is the only visible partition of a split GPU, as in a container that opens one
// partition, is alone on its socket and still reports its partition's own GFX activity. The fake
// lists partition 0, whose GPU reports two partitions, or partition 1, whose KFD partition ID is
// 1; amdsmi_get_gpu_activity() reports the whole GPU's on either.
TEST(FieldValues, TheOnlyVisiblePartitionOfASplitGpuReportsItsOwnUtilization) {
  const struct {
    const char* from;  // RDC_FAKE_LISTED_FROM: the partition the fake lists
    int64_t util;      // its own GFX activity
  } cases[] = {{"0", 100}, {"1", 0}};
  for (const auto& c : cases) {
    SCOPED_TRACE(std::string("partition ") + c.from);
    with_fake({{"RDC_FAKE_GPUS", "1"},
               {"RDC_FAKE_PARTITIONS", "2"},
               {"RDC_FAKE_LISTED", "1"},
               {"RDC_FAKE_LISTED_FROM", c.from},
               {"RDC_FAKE_XCC_BUSY", "100,100,100,100,0,0,0,0"}},
              [&c](RdcMetricFetcherImpl& fetcher) {
                ASSERT_EQ(amd::rdc::get_flat_gpu_table()->size(), 1u);
                amdsmi_kfd_info_t kfd = {};
                ASSERT_EQ(amdsmi_get_gpu_kfd_info(handle_of(0), &kfd), AMDSMI_STATUS_SUCCESS);
                ASSERT_EQ(kfd.current_partition_id, std::stoul(c.from));
                amdsmi_engine_usage_t usage = {};
                ASSERT_EQ(amdsmi_get_gpu_activity(handle_of(0), &usage), AMDSMI_STATUS_SUCCESS);
                ASSERT_NE(usage.gfx_activity, c.util);
                rdc_field_value value = dirty_value();
                ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_FI_GPU_UTIL, &value), RDC_ST_OK);
                EXPECT_EQ(value.status, RDC_ST_OK);
                EXPECT_EQ(value.type, INTEGER);
                EXPECT_EQ(value.value.l_int, c.util);
              });
  }
}

// More CPER entries than the headers buffer holds, which amd-smi never reports:
// only the buffer's entries are read. Under AddressSanitizer, a read past it is
// reported.
TEST(FieldValues, CperEntriesStopAtTheBuffer) {
  with_fake({{"RDC_FAKE_CPER_COUNT", "300"}}, [](RdcMetricFetcherImpl& fetcher) {
    std::vector<char> data(64 * 1024);
    uint64_t data_size = data.size();
    std::vector<amdsmi_cper_hdr_t*> headers(256, nullptr);
    uint64_t count = headers.size();
    uint64_t cursor = 0;
    const uint32_t severities = (1u << AMDSMI_CPER_SEV_FATAL) |
                                (1u << AMDSMI_CPER_SEV_NON_FATAL_CORRECTED) |
                                (1u << AMDSMI_CPER_SEV_NON_FATAL_UNCORRECTED);
    ASSERT_EQ(amdsmi_get_gpu_cper_entries(handle_of(0), severities, data.data(), &data_size,
                                          headers.data(), &count, &cursor),
              AMDSMI_STATUS_SUCCESS);
    ASSERT_EQ(count, 300u);
    rdc_field_value value = dirty_value();
    ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_FI_AFID, &value), RDC_ST_OK);
    EXPECT_EQ(value.type, STRING);
    EXPECT_STREQ(value.value.str, "N/A");  // the fake's record has no AFID
  });
}

// AMD SMI checks a CPER record's own length against the bytes RDC says the record has: from
// the record's start to the end of what AMD SMI wrote, not the length the record claims.
TEST(FieldValues, ACperRecordIsReadOnlyWithinTheData) {
  const Knobs records = {{"RDC_FAKE_CPER_COUNT", "2"}, {"RDC_FAKE_CPER_AFID", "7"}};
  with_fake(records, [](RdcMetricFetcherImpl& fetcher) {
    rdc_field_value value = dirty_value();
    ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_FI_AFID, &value), RDC_ST_OK);
    EXPECT_STREQ(value.value.str, "7:CORRECTED,7:CORRECTED");
  });
  // From its start, the first record has 256 bytes of data, the second 128.
  Knobs partly = records;
  partly.emplace_back("RDC_FAKE_CPER_LENGTH", "200");
  with_fake(partly, [](RdcMetricFetcherImpl& fetcher) {
    rdc_field_value value = dirty_value();
    ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_FI_AFID, &value), RDC_ST_OK);
    EXPECT_STREQ(value.value.str, "7:CORRECTED");
  });
  Knobs longer = records;
  longer.emplace_back("RDC_FAKE_CPER_LENGTH", "4096");  // the 2 records are 256 bytes
  with_fake(longer, [](RdcMetricFetcherImpl& fetcher) {
    rdc_field_value value = dirty_value();
    ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_FI_AFID, &value), RDC_ST_OK);
    EXPECT_STREQ(value.value.str, "N/A");
  });
  // AMD SMI reports 100 bytes of data: the first record does not fit in them, and the second
  // starts past them, so RDC reads neither.
  Knobs fewer = records;
  fewer.emplace_back("RDC_FAKE_CPER_BYTES", "100");
  with_fake(fewer, [](RdcMetricFetcherImpl& fetcher) {
    rdc_field_value value = dirty_value();
    ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_FI_AFID, &value), RDC_ST_OK);
    EXPECT_STREQ(value.value.str, "N/A");
  });
}

// A library that reports success without writing its output (RDC_FAKE_UNFILLED)
// leaves RDC's zeroed structure, not what the stack held: the value read is the
// same after the stack held 0xA5 bytes as after it held 0x5A bytes.
struct Unfilled {
  rdc_field_t field;
  const char* api;
};

class UnfilledOutput : public ::testing::TestWithParam<Unfilled> {};

TEST_P(UnfilledOutput, GivesAValueThatDoesNotDependOnTheStack) {
  const Unfilled c = GetParam();
  with_fake({{"RDC_FAKE_UNFILLED", c.api}}, [&c](RdcMetricFetcherImpl& fetcher) {
    rdc_field_value read[2] = {};
    const unsigned char dirt[2] = {0xA5, 0x5A};
    for (int i = 0; i < 2; ++i) {
      dirty_stack(dirt[i]);
      ASSERT_TRUE(shows_dirt(dirt[i])) << "this build leaves no dirt in a new frame";
      dirty_stack(dirt[i]);
      fetcher.fetch_smi_field(0, c.field, &read[i]);
    }
    EXPECT_EQ(read[0].status, read[1].status);
    EXPECT_EQ(read[0].type, read[1].type);
    EXPECT_EQ(memcmp(&read[0].value, &read[1].value, sizeof(read[0].value)), 0)
        << read[0].value.l_int << " then " << read[1].value.l_int;
  });
}

INSTANTIATE_TEST_SUITE_P(
    FieldValues, UnfilledOutput,
    ::testing::Values(Unfilled{RDC_FI_ECC_SDMA_CE, "amdsmi_get_gpu_ecc_count"},
                      Unfilled{RDC_FI_ECC_CORRECT_TOTAL, "amdsmi_get_gpu_ecc_count"},
                      Unfilled{RDC_FI_ECC_SDMA_DE, "amdsmi_get_gpu_ecc_count"},
                      Unfilled{RDC_FI_ECC_DEFERRED_TOTAL, "amdsmi_get_gpu_ecc_count"},
                      Unfilled{RDC_FI_PCIE_BANDWIDTH, "amdsmi_get_gpu_metrics_info"},
                      Unfilled{RDC_FI_GPU_MEMORY_ACTIVITY, "amdsmi_get_gpu_activity"},
                      Unfilled{RDC_FI_GPU_MEMORY_MAX_BANDWIDTH, "amdsmi_get_gpu_vram_info"},
                      Unfilled{RDC_FI_GPU_MEMORY_CUR_BANDWIDTH, "amdsmi_get_gpu_metrics_info"},
                      Unfilled{RDC_FI_GPU_MEMORY_CUR_BANDWIDTH, "amdsmi_get_gpu_vram_info"},
                      Unfilled{RDC_FI_KFD_ID, "amdsmi_get_gpu_kfd_info"},
                      Unfilled{RDC_FI_GPU_UTIL, "amdsmi_get_gpu_activity"},
                      Unfilled{RDC_FI_DEV_NAME, "amdsmi_get_gpu_asic_info"},
                      Unfilled{RDC_FI_UUID, "amdsmi_get_gpu_asic_info"},
                      Unfilled{RDC_FI_GPU_MM_DEC_UTIL, "amdsmi_get_utilization_count"},
                      Unfilled{RDC_HEALTH_PCIE_REPLAY_COUNT, "amdsmi_get_pcie_info"},
                      Unfilled{RDC_HEALTH_LOW_UTIL_ACC, "amdsmi_get_violation_status"}),
    [](const ::testing::TestParamInfo<Unfilled>& info) {
      return "Field" + std::to_string(info.param.field) + "_" + info.param.api;
    });

// The same for the GPU metrics that a bulk fetch reads.
TEST(FieldValues, ABulkFetchOfUnfilledMetricsDoesNotDependOnTheStack) {
  with_fake({{"RDC_FAKE_UNFILLED", "amdsmi_get_gpu_metrics_info"}},
            [](RdcMetricFetcherImpl& fetcher) {
              rdc_gpu_field_t fields[] = {{0, RDC_FI_GPU_CLOCK}, {0, RDC_FI_GPU_TEMP}};
              std::vector<rdc_gpu_field_value_t> read[2];
              const unsigned char dirt[2] = {0xA5, 0x5A};
              for (int i = 0; i < 2; ++i) {
                dirty_stack(dirt[i]);
                ASSERT_TRUE(shows_dirt(dirt[i])) << "this build leaves no dirt in a new frame";
                dirty_stack(dirt[i]);
                ASSERT_EQ(fetcher.bulk_fetch_smi_fields(fields, 2, read[i]), RDC_ST_OK);
              }
              ASSERT_EQ(read[0].size(), 2u);
              ASSERT_EQ(read[1].size(), 2u);
              for (size_t j = 0; j < 2; ++j) {
                const rdc_field_value& a = read[0][j].field_value;
                const rdc_field_value& b = read[1][j].field_value;
                EXPECT_EQ(a.status, b.status) << "field " << a.field_id;
                EXPECT_EQ(memcmp(&a.value, &b.value, sizeof(a.value)), 0)
                    << "field " << a.field_id << ": " << a.value.l_int << " then " << b.value.l_int;
              }
            });
}

// ---------------------------------------------------------------------------
// Statuses, the bulk fetch, partitions, event counters, telemetry records and
// instance profiles
// ---------------------------------------------------------------------------

// Whether this process may start an event counter: RDC raises CAP_DAC_OVERRIDE for it,
// and without it the start fails before AMD SMI is called.
bool can_start_counters() {
  amd::rdc::ScopedCapability capability(CAP_DAC_OVERRIDE, CAP_EFFECTIVE);
  return capability.error() == 0;
}

// A value that fails to read carries the RDC status of the failure. AMD SMI numbers
// its statuses differently: its INVAL (1) is RDC's NOT_SUPPORTED, and its
// NOT_SUPPORTED (2) RDC's SMI_ERROR.
TEST(FieldStatus, AFailedReadCarriesItsRdcStatus) {
  const std::string not_supported = "=AMDSMI_STATUS_NOT_SUPPORTED";
  const std::string inval = "=AMDSMI_STATUS_INVAL";
  const Knobs two_partitions = {{"RDC_FAKE_GPUS", "1"}, {"RDC_FAKE_PARTITIONS", "2"}};
  Knobs memory_fails = two_partitions;
  memory_fails.emplace_back("RDC_FAKE_FAIL", "amdsmi_get_gpu_memory_total" + not_supported);
  Knobs no_partition_reading = two_partitions;
  no_partition_reading.emplace_back("RDC_FAKE_SENTINEL", "amdsmi_get_gpu_partition_metrics_info@1");
  const struct {
    const char* what;
    Knobs knobs;
    uint32_t index;
    rdc_field_t field;
    int status;
  } cases[] = {
      {"power, not supported",
       {{"RDC_FAKE_FAIL", "amdsmi_get_power_info" + not_supported}},
       0,
       RDC_FI_POWER_USAGE,
       RDC_ST_NOT_SUPPORTED},
      {"power, invalid argument",
       {{"RDC_FAKE_FAIL", "amdsmi_get_power_info" + inval}},
       0,
       RDC_FI_POWER_USAGE,
       RDC_ST_BAD_PARAMETER},
      {"XGMI read",
       {{"RDC_FAKE_FAIL", "amdsmi_get_gpu_metrics_info" + not_supported}},
       0,
       RDC_FI_XGMI_0_READ_KB,
       RDC_ST_NOT_SUPPORTED},
      {"PCIe replay count, a health field",
       {{"RDC_FAKE_FAIL", "amdsmi_get_pcie_info" + inval}},
       0,
       RDC_HEALTH_PCIE_REPLAY_COUNT,
       RDC_ST_BAD_PARAMETER},
      {"partition memory total", memory_fails, partition(0, 1), RDC_FI_GPU_MEMORY_TOTAL,
       RDC_ST_NOT_SUPPORTED},
      {"partition utilization without an XCC reading", no_partition_reading, partition(0, 1),
       RDC_FI_GPU_UTIL, RDC_ST_NO_DATA},
      {"no such field", {}, 0, static_cast<rdc_field_t>(9999), RDC_ST_NOT_SUPPORTED},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.what);
    with_fake(c.knobs, [&c](RdcMetricFetcherImpl& fetcher) {
      rdc_field_value value = dirty_value();
      EXPECT_NE(fetcher.fetch_smi_field(c.index, c.field, &value), RDC_ST_OK);
      EXPECT_EQ(value.status, c.status);
    });
  }
}

// A GPU AMD SMI cannot find: the value and the event counter report the lookup's
// status, not that of a call made with a null handle.
TEST(FieldStatus, AMissingGpuReportsTheLookup) {
  with_fake({}, [](RdcMetricFetcherImpl& fetcher) {
    amdsmi_processor_handle handle = nullptr;
    const amdsmi_status_t lookup = amd::rdc::get_processor_handle_from_id(100, &handle);
    ASSERT_NE(lookup, AMDSMI_STATUS_SUCCESS);
    const rdc_status_t expected = amd::rdc::Smi2RdcError(lookup);
    ASSERT_NE(expected, RDC_ST_BAD_PARAMETER) << "the same as a null handle's";
    rdc_field_value value = dirty_value();
    EXPECT_NE(fetcher.fetch_smi_field(100, RDC_FI_GPU_CLOCK, &value), RDC_ST_OK);
    EXPECT_EQ(value.status, static_cast<int>(expected));
    EXPECT_EQ(fetcher.acquire_smi_handle({100, RDC_EVNT_XGMI_0_THRPUT}), expected);
  });
}

// RdcSmiLib reports an event counter that fails to start or to stop; a field without a
// counter, and a counter already started, are no failure.
TEST(FieldStatus, AWatchReportsACounterThatFailsToStart) {
  const rdc_status_t expected = can_start_counters() ? RDC_ST_INSUFF_RESOURCES : RDC_ST_PERM_ERROR;
  with_fake({{"RDC_FAKE_FAIL", "amdsmi_gpu_create_counter=AMDSMI_STATUS_OUT_OF_RESOURCES"}},
            [expected](RdcMetricFetcherImpl& fetcher) {
              amd::rdc::RdcMetricFetcherPtr mf(&fetcher, [](amd::rdc::RdcMetricFetcher*) {});
              auto lib = std::make_shared<amd::rdc::RdcSmiLib>(mf);
              rdc_gpu_field_t plain = {0, RDC_FI_GPU_TEMP};
              EXPECT_EQ(lib->rdc_telemetry_fields_watch(&plain, 1), RDC_ST_OK);
              rdc_gpu_field_t counter = {0, RDC_EVNT_XGMI_0_THRPUT};
              EXPECT_EQ(lib->rdc_telemetry_fields_watch(&counter, 1), expected);
            });
}

// A stop that AMD SMI reports as not supported is a failure too.
TEST(FieldStatus, AnUnwatchReportsACounterThatFailsToStop) {
  if (!can_start_counters()) {
    GTEST_SKIP() << "starting an event counter takes CAP_DAC_OVERRIDE";
  }
  struct Case {
    const char* status;
    rdc_status_t expected;
  };
  for (const Case& c : {Case{"AMDSMI_STATUS_UNKNOWN_ERROR", RDC_ST_UNKNOWN_ERROR},
                        Case{"AMDSMI_STATUS_NOT_SUPPORTED", RDC_ST_NOT_SUPPORTED}}) {
    SCOPED_TRACE(c.status);
    const rdc_status_t expected = c.expected;
    with_armed_fake(
        "stop", {{"RDC_FAKE_FAIL", std::string("amdsmi_gpu_control_counter=") + c.status}},
        [expected](RdcMetricFetcherImpl& fetcher, const std::function<void()>& arm) {
          amd::rdc::RdcMetricFetcherPtr mf(&fetcher, [](amd::rdc::RdcMetricFetcher*) {});
          auto lib = std::make_shared<amd::rdc::RdcSmiLib>(mf);
          rdc_gpu_field_t counter = {0, RDC_EVNT_XGMI_0_THRPUT};
          ASSERT_EQ(lib->rdc_telemetry_fields_watch(&counter, 1), RDC_ST_OK);
          EXPECT_EQ(lib->rdc_telemetry_fields_watch(&counter, 1), RDC_ST_OK);  // started
          rdc_gpu_field_t plain = {0, RDC_FI_GPU_TEMP};
          EXPECT_EQ(lib->rdc_telemetry_fields_unwatch(&plain, 1), RDC_ST_OK);
          rdc_gpu_field_t never = {0, RDC_EVNT_XGMI_1_THRPUT};  // no counter started
          EXPECT_EQ(lib->rdc_telemetry_fields_unwatch(&never, 1), RDC_ST_OK);
          arm();
          EXPECT_EQ(lib->rdc_telemetry_fields_unwatch(&counter, 1), expected);
        });
  }
}

// A failed PCIe throughput read is read again a second later: of the async read, only a
// value or "not supported" is kept for its 30 seconds.
TEST(FieldStatus, AFailedPcieReadIsReadAgain) {
  with_fake({{"RDC_FAKE_FAIL_ONCE", "amdsmi_get_gpu_pci_throughput"}},
            [](RdcMetricFetcherImpl& fetcher) {
              bool read = false;
              for (int i = 0; i < 500 && !read; ++i) {  // at most 10 s
                rdc_field_value value = dirty_value();
                read = fetcher.fetch_smi_field(0, RDC_FI_PCIE_TX, &value) == RDC_ST_OK;
                if (!read) std::this_thread::sleep_for(std::chrono::milliseconds(20));
              }
              EXPECT_TRUE(read) << "the failed read was kept";
            });
}

std::vector<uint32_t> gpus_of(const std::vector<rdc_gpu_field_value_t>& values) {
  std::vector<uint32_t> gpus;
  for (const auto& v : values) gpus.push_back(v.gpu_index);
  return gpus;
}

// One GPU's failed metrics read leaves that GPU's fields to the per-field fetch, for
// that call only; the other GPU's are read in bulk.
TEST(FieldStatus, TheBulkFetchOutlivesAFailedMetricsRead) {
  with_armed_fake("bulk",
                  {{"RDC_FAKE_GPUS", "2"}, {"RDC_FAKE_FAIL_ONCE", "amdsmi_get_gpu_metrics_info@0"}},
                  [](RdcMetricFetcherImpl& fetcher, const std::function<void()>& arm) {
                    rdc_gpu_field_t fields[] = {{0, RDC_FI_GPU_TEMP}, {1, RDC_FI_GPU_TEMP}};
                    std::vector<rdc_gpu_field_value_t> results;
                    arm();
                    fetcher.bulk_fetch_smi_fields(fields, 2, results);
                    EXPECT_EQ(gpus_of(results), std::vector<uint32_t>{1});
                    results.clear();
                    EXPECT_EQ(fetcher.bulk_fetch_smi_fields(fields, 2, results), RDC_ST_OK);
                    EXPECT_EQ(gpus_of(results), (std::vector<uint32_t>{0, 1}));
                  });
}

// A partition's clock and activity are not read in bulk, from the whole GPU's metrics:
// they go to the partition's own read. Its temperature is still read in bulk.
TEST(FieldStatus, TheBulkFetchLeavesAPartitionsClockAndActivityToItsOwnRead) {
  with_fake(
      {{"RDC_FAKE_GPUS", "1"}, {"RDC_FAKE_PARTITIONS", "2"}}, [](RdcMetricFetcherImpl& fetcher) {
        rdc_gpu_field_t fields[] = {{partition(0, 1), RDC_FI_GPU_UTIL},
                                    {partition(0, 1), RDC_FI_GPU_CLOCK},
                                    {partition(0, 1), RDC_FI_GPU_TEMP},
                                    {0, RDC_FI_GPU_CLOCK}};
        std::vector<rdc_gpu_field_value_t> results;
        ASSERT_EQ(fetcher.bulk_fetch_smi_fields(fields, 4, results), RDC_ST_OK);
        std::set<std::pair<uint32_t, uint32_t>> read;
        for (const auto& v : results) read.insert({v.gpu_index, v.field_value.field_id});
        EXPECT_EQ(read, (std::set<std::pair<uint32_t, uint32_t>>{
                            {0, RDC_FI_GPU_CLOCK}, {partition(0, 1), RDC_FI_GPU_TEMP}}));
        // Its own read reports its partition's activity; the fake's XCCs are as busy as the GPU.
        rdc_field_value value = dirty_value();
        EXPECT_EQ(fetcher.fetch_smi_field(partition(0, 1), RDC_FI_GPU_UTIL, &value), RDC_ST_OK);
        EXPECT_EQ(value.value.l_int, Gpu0::GFX_ACTIVITY_PCT);
      });
}

// Nor is the utilization of a GPU listed as one partition of a split GPU: its gpu_metrics has the
// whole GPU's activity. Its own read, which a bulk fetch's caller makes for the fields the bulk
// fetch leaves out (RdcSmiLib), reports its partition's. A GPU that is not split is still read
// in bulk.
TEST(FieldStatus, TheBulkFetchLeavesAListedPartitionsUtilizationToItsOwnRead) {
  with_fake({{"RDC_FAKE_GPUS", "2"},
             {"RDC_FAKE_PARTITIONS", "2"},
             {"RDC_FAKE_XCC_BUSY", "100,100,100,100,0,0,0,0"}},
            [](RdcMetricFetcherImpl& fetcher) {
              // GPUs 0 and 1 are the partitions of fake GPU 0, GPUs 2 and 3 those of fake GPU 1.
              rdc_gpu_field_t fields[] = {{0, RDC_FI_GPU_UTIL},
                                          {1, RDC_FI_GPU_UTIL},
                                          {2, RDC_FI_GPU_UTIL},
                                          {3, RDC_FI_GPU_UTIL},
                                          {0, RDC_FI_GPU_TEMP}};
              std::vector<rdc_gpu_field_value_t> results;
              ASSERT_EQ(fetcher.bulk_fetch_smi_fields(fields, 5, results), RDC_ST_OK);
              ASSERT_EQ(results.size(), 1u);
              EXPECT_EQ(results[0].gpu_index, 0u);
              EXPECT_EQ(results[0].field_value.field_id, RDC_FI_GPU_TEMP);
              const int64_t own[] = {100, 0, 100, 0};
              for (uint32_t gpu = 0; gpu < 4; ++gpu) {
                rdc_field_value value = dirty_value();
                ASSERT_EQ(fetcher.fetch_smi_field(gpu, RDC_FI_GPU_UTIL, &value), RDC_ST_OK);
                EXPECT_EQ(value.value.l_int, own[gpu]) << "GPU " << gpu;
              }
            });
  with_fake({{"RDC_FAKE_GPUS", "3"},
             {"RDC_FAKE_PARTITIONS", "1"},
             {"RDC_FAKE_XCC_BUSY", "100,100,100,100,0,0,0,0"}},
            [](RdcMetricFetcherImpl& fetcher) {
              // Three GPUs in SPX. GPU 100 does not exist: nothing reads it.
              rdc_gpu_field_t fields[] = {{0, RDC_FI_GPU_UTIL},
                                          {1, RDC_FI_GPU_UTIL},
                                          {2, RDC_FI_GPU_UTIL},
                                          {100, RDC_FI_GPU_UTIL}};
              std::vector<rdc_gpu_field_value_t> results;
              ASSERT_EQ(fetcher.bulk_fetch_smi_fields(fields, 4, results), RDC_ST_OK);
              EXPECT_EQ(gpus_of(results), (std::vector<uint32_t>{0, 1, 2}));
              ASSERT_FALSE(results.empty());
              EXPECT_EQ(results[0].field_value.value.l_int, Gpu0::GFX_ACTIVITY_PCT);
            });
}

// So is that of a GPU that is the only visible partition of a split GPU, alone on its socket: the
// fake lists partition 0, or partition 1, of each of its two GPUs (RDC GPUs 0 and 1).
TEST(FieldStatus, TheBulkFetchLeavesTheOnlyVisiblePartitionsUtilizationToItsOwnRead) {
  const struct {
    const char* from;  // RDC_FAKE_LISTED_FROM: the partition the fake lists
    int64_t util;      // its own GFX activity
  } cases[] = {{"0", 100}, {"1", 0}};
  for (const auto& c : cases) {
    SCOPED_TRACE(std::string("partition ") + c.from);
    with_fake({{"RDC_FAKE_GPUS", "2"},
               {"RDC_FAKE_PARTITIONS", "2"},
               {"RDC_FAKE_LISTED", "1"},
               {"RDC_FAKE_LISTED_FROM", c.from},
               {"RDC_FAKE_XCC_BUSY", "100,100,100,100,0,0,0,0"}},
              [&c](RdcMetricFetcherImpl& fetcher) {
                ASSERT_EQ(amd::rdc::get_flat_gpu_table()->size(), 2u);
                rdc_gpu_field_t fields[] = {
                    {0, RDC_FI_GPU_UTIL}, {1, RDC_FI_GPU_UTIL}, {1, RDC_FI_GPU_TEMP}};
                std::vector<rdc_gpu_field_value_t> results;
                ASSERT_EQ(fetcher.bulk_fetch_smi_fields(fields, 3, results), RDC_ST_OK);
                ASSERT_EQ(results.size(), 1u);
                EXPECT_EQ(results[0].gpu_index, 1u);
                EXPECT_EQ(results[0].field_value.field_id, RDC_FI_GPU_TEMP);
                for (uint32_t gpu : {0u, 1u}) {
                  rdc_field_value value = dirty_value();
                  ASSERT_EQ(fetcher.fetch_smi_field(gpu, RDC_FI_GPU_UTIL, &value), RDC_ST_OK);
                  EXPECT_EQ(value.value.l_int, c.util) << "GPU " << gpu;
                }
              });
  }
}

// A listed partition whose own read fails, or reports no XCC, has no utilization from that read,
// rather than the whole GPU's: its value never changes scope. One without partition metrics has
// no row of its own in gpu_metrics 1.9 either. The next read that succeeds reports its own again.
TEST(FieldStatus, AListedPartitionWithoutItsOwnUtilizationHasNone) {
  const Knobs split = {{"RDC_FAKE_GPUS", "1"},
                       {"RDC_FAKE_PARTITIONS", "2"},
                       {"RDC_FAKE_XCC_BUSY", "100,100,100,100,0,0,0,0"}};
  auto read = [](RdcMetricFetcherImpl& fetcher, uint32_t gpu, rdc_field_value* value) {
    *value = dirty_value();
    return fetcher.fetch_smi_field(gpu, RDC_FI_GPU_UTIL, value);
  };
  Knobs fails = split;
  fails.emplace_back("RDC_FAKE_XCP_STATS", "gpu");
  fails.emplace_back("RDC_FAKE_FAIL",
                     "amdsmi_get_gpu_partition_metrics_info@1=AMDSMI_STATUS_NOT_SUPPORTED");
  with_fake(fails, [&read](RdcMetricFetcherImpl& fetcher) {
    rdc_field_value value;
    EXPECT_NE(read(fetcher, 1, &value), RDC_ST_OK);
    EXPECT_EQ(value.status, RDC_ST_NOT_SUPPORTED);
    EXPECT_EQ(value.value.l_int, 0);
    ASSERT_EQ(read(fetcher, 0, &value), RDC_ST_OK);
    EXPECT_EQ(value.value.l_int, 100);
  });
  Knobs no_reading = split;
  no_reading.emplace_back("RDC_FAKE_SENTINEL", "amdsmi_get_gpu_partition_metrics_info@0");
  with_fake(no_reading, [&read](RdcMetricFetcherImpl& fetcher) {
    rdc_field_value value;
    EXPECT_NE(read(fetcher, 0, &value), RDC_ST_OK);
    EXPECT_EQ(value.status, RDC_ST_NO_DATA);
    EXPECT_EQ(value.value.l_int, 0);
    ASSERT_EQ(read(fetcher, 1, &value), RDC_ST_OK);
    EXPECT_EQ(value.value.l_int, 0);
  });
  Knobs once = split;
  once.emplace_back("RDC_FAKE_FAIL_ONCE", "amdsmi_get_gpu_partition_metrics_info@0");
  with_fake(once, [&read](RdcMetricFetcherImpl& fetcher) {
    rdc_field_value value;
    EXPECT_NE(read(fetcher, 0, &value), RDC_ST_OK);
    EXPECT_EQ(value.status, RDC_ST_UNKNOWN_ERROR);
    EXPECT_EQ(value.value.l_int, 0);
    ASSERT_EQ(read(fetcher, 0, &value), RDC_ST_OK);
    EXPECT_EQ(value.value.l_int, 100);
  });
}

// A partition instance whose own partition metrics fail to read, or have no reading, has no
// activity from that read, rather than a value from the whole GPU's xcp_stats: its value never
// changes source or scope. Only a GPU without partition metrics reads those.
TEST(FieldStatus, APartitionInstanceWithoutItsOwnReadingHasNone) {
  const Knobs dpx = {{"RDC_FAKE_GPUS", "1"},
                     {"RDC_FAKE_PARTITIONS", "2"},
                     {"RDC_FAKE_XCC_BUSY", "100,100,100,100,60,60,60,60"},
                     {"RDC_FAKE_VCN_BUSY", "30,30,20,20"}};
  // Partition 1's read fails, while its row of the whole GPU's (gpu_metrics 1.8) has its values.
  Knobs fails = dpx;
  fails.emplace_back("RDC_FAKE_XCP_STATS", "partition");
  fails.emplace_back("RDC_FAKE_FAIL", "amdsmi_get_gpu_partition_metrics_info@1");
  with_fake(fails, [](RdcMetricFetcherImpl& fetcher) {
    amdsmi_gpu_metrics_t gpu = {};
    ASSERT_EQ(amdsmi_get_gpu_metrics_info(handle_of(0), &gpu), AMDSMI_STATUS_SUCCESS);
    ASSERT_EQ(gpu.xcp_stats[1].gfx_busy_inst[0], 60u);
    ASSERT_EQ(gpu.xcp_stats[1].vcn_busy[0], 20u);
    for (rdc_field_t field : {RDC_FI_GPU_UTIL, RDC_FI_GPU_MM_DEC_UTIL}) {
      SCOPED_TRACE("field " + std::to_string(field));
      EXPECT_EQ(read_field(fetcher, partition(0, 1), field), none(RDC_ST_UNKNOWN_ERROR));
    }
    EXPECT_EQ(read_field(fetcher, partition(0, 0), RDC_FI_GPU_UTIL), value_of(100));
    EXPECT_EQ(read_field(fetcher, partition(0, 0), RDC_FI_GPU_MM_DEC_UTIL), value_of(30));
  });
  // Partition 0's metrics have no reading, while row 0 of the whole GPU's (gpu_metrics 1.9) has
  // every XCC and decoder of the GPU.
  Knobs no_reading = dpx;
  no_reading.emplace_back("RDC_FAKE_XCP_STATS", "gpu");
  no_reading.emplace_back("RDC_FAKE_SENTINEL", "amdsmi_get_gpu_partition_metrics_info@0");
  with_fake(no_reading, [](RdcMetricFetcherImpl& fetcher) {
    amdsmi_gpu_metrics_t metrics = {};
    ASSERT_EQ(amdsmi_get_gpu_partition_metrics_info(handle_of(partition(0, 0)), &metrics),
              AMDSMI_STATUS_SUCCESS);
    ASSERT_EQ(metrics.xcp_stats[0].gfx_busy_inst[0], UINT32_MAX);
    ASSERT_EQ(metrics.xcp_stats[0].vcn_busy[0], UINT16_MAX);
    ASSERT_EQ(amdsmi_get_gpu_metrics_info(handle_of(0), &metrics), AMDSMI_STATUS_SUCCESS);
    ASSERT_EQ(metrics.xcp_stats[0].gfx_busy_inst[0], 100u);
    ASSERT_EQ(metrics.xcp_stats[0].vcn_busy[0], 30u);
    for (rdc_field_t field : {RDC_FI_GPU_UTIL, RDC_FI_GPU_MM_DEC_UTIL}) {
      SCOPED_TRACE("field " + std::to_string(field));
      EXPECT_EQ(read_field(fetcher, partition(0, 0), field), none(RDC_ST_NO_DATA));
    }
    EXPECT_EQ(read_field(fetcher, partition(0, 1), RDC_FI_GPU_UTIL), value_of(60));
    EXPECT_EQ(read_field(fetcher, partition(0, 1), RDC_FI_GPU_MM_DEC_UTIL), value_of(20));
  });
}

// Nor are a partition's PCIe counts, which its own read does not report.
TEST(FieldStatus, TheBulkFetchLeavesAPartitionsPcieCountsToItsOwnRead) {
  with_fake({{"RDC_FAKE_GPUS", "1"}, {"RDC_FAKE_PARTITIONS", "2"}},
            [](RdcMetricFetcherImpl& fetcher) {
              rdc_gpu_field_t fields[] = {{partition(0, 1), RDC_FI_PCIE_NAK_SENT_COUNT_ACC},
                                          {partition(0, 1), RDC_FI_PCIE_NAK_RCVD_COUNT_ACC},
                                          {partition(0, 1), RDC_FI_PCIE_LC_PERF_OTHER_END_RECOVERY},
                                          {0, RDC_FI_PCIE_NAK_SENT_COUNT_ACC}};
              std::vector<rdc_gpu_field_value_t> results;
              ASSERT_EQ(fetcher.bulk_fetch_smi_fields(fields, 4, results), RDC_ST_OK);
              EXPECT_EQ(gpus_of(results), std::vector<uint32_t>{0});
              for (int i = 0; i < 3; ++i) {
                rdc_field_value value = dirty_value();
                EXPECT_NE(fetcher.fetch_smi_field(fields[i].gpu_index, fields[i].field_id, &value),
                          RDC_ST_OK)
                    << "field " << fields[i].field_id;
              }
            });
}

// A partition instance reads its identity from its own AMD SMI handle: when AMD SMI fails the
// ASIC info of partition 1 of GPU 0, the identity fields fail for g0.1 as for the GPU index 1,
// and read the values of the GPU index for the other partitions.
TEST(FieldValues, APartitionInstanceReadsItsIdentityFromItsOwnHandle) {
  with_fake({{"RDC_FAKE_GPUS", "1"},
             {"RDC_FAKE_PARTITIONS", "3"},
             {"RDC_FAKE_FAIL", "amdsmi_get_gpu_asic_info@1=AMDSMI_STATUS_UNKNOWN_ERROR"}},
            [](RdcMetricFetcherImpl& fetcher) {
              for (rdc_field_t field :
                   {RDC_FI_DEV_NAME, RDC_FI_OAM_ID, RDC_FI_DEV_ID, RDC_FI_REV_ID,
                    RDC_FI_TARGET_GRAPHICS_VERSION, RDC_FI_NUM_OF_COMPUTE_UNITS, RDC_FI_UUID}) {
                SCOPED_TRACE("field " + std::to_string(field));
                for (uint32_t p = 0; p < 3; ++p) {
                  SCOPED_TRACE("partition " + std::to_string(p));
                  rdc_field_value listed = dirty_value();
                  rdc_field_value instance = dirty_value();
                  const rdc_status_t want = fetcher.fetch_smi_field(p, field, &listed);
                  EXPECT_EQ(want == RDC_ST_OK, p != 1);
                  ASSERT_EQ(fetcher.fetch_smi_field(partition(0, p), field, &instance), want);
                  if (want != RDC_ST_OK) continue;
                  ASSERT_EQ(instance.type, listed.type);
                  if (listed.type == STRING) {
                    EXPECT_STREQ(instance.value.str, listed.value.str);
                  } else {
                    EXPECT_EQ(instance.value.l_int, listed.value.l_int);
                  }
                }
              }
            });
}

// Every partition instance reads the VRAM total of its own AMD SMI handle, as the GPU index of
// the same partition does: when AMD SMI fails it for partition 1, only g0.1 fails. RDC divided
// partition 0's total by the partition count.
TEST(FieldValues, EveryPartitionInstanceReadsItsOwnMemoryTotal) {
  for (uint32_t parts : {3u, 6u}) {
    SCOPED_TRACE("partitions " + std::to_string(parts));
    with_fake(
        {{"RDC_FAKE_GPUS", "1"}, {"RDC_FAKE_PARTITIONS", std::to_string(parts)}},
        [parts](RdcMetricFetcherImpl& fetcher) {
          for (uint32_t p = 0; p < parts; ++p) {
            SCOPED_TRACE("partition " + std::to_string(p));
            rdc_field_value listed = dirty_value();
            rdc_field_value instance = dirty_value();
            ASSERT_EQ(fetcher.fetch_smi_field(p, RDC_FI_GPU_MEMORY_TOTAL, &listed), RDC_ST_OK);
            ASSERT_EQ(fetcher.fetch_smi_field(partition(0, p), RDC_FI_GPU_MEMORY_TOTAL, &instance),
                      RDC_ST_OK);
            EXPECT_GT(listed.value.l_int, 0);
            EXPECT_EQ(instance.value.l_int, listed.value.l_int);
          }
        });
  }
  with_fake({{"RDC_FAKE_GPUS", "1"},
             {"RDC_FAKE_PARTITIONS", "3"},
             {"RDC_FAKE_FAIL", "amdsmi_get_gpu_memory_total@1=AMDSMI_STATUS_UNKNOWN_ERROR"}},
            [](RdcMetricFetcherImpl& fetcher) {
              for (uint32_t p = 0; p < 3; ++p) {
                SCOPED_TRACE("partition " + std::to_string(p));
                rdc_field_value instance = dirty_value();
                EXPECT_EQ(fetcher.fetch_smi_field(partition(0, p), RDC_FI_GPU_MEMORY_TOTAL,
                                                  &instance) == RDC_ST_OK,
                          p != 1);
              }
            });
}

// A partition instance names itself as the GPU index of the same partition does, also partition
// 0 of a GPU without partitions: rdc_device_get_attributes() failed with RDC_ST_SMI_ERROR for
// every partition instance.
TEST(FieldValues, APartitionInstanceHasTheIdentityOfItsPartition) {
  for (uint32_t parts : {1u, 3u}) {
    SCOPED_TRACE("partitions " + std::to_string(parts));
    with_fake(
        {{"RDC_FAKE_GPUS", "2"}, {"RDC_FAKE_PARTITIONS", std::to_string(parts)}},
        [parts](RdcMetricFetcherImpl& fetcher) {
          for (uint32_t gpu = 0; gpu < 2; ++gpu) {
            for (uint32_t p = 0; p < parts; ++p) {
              for (rdc_field_t field :
                   {RDC_FI_DEV_NAME, RDC_FI_DEV_ID, RDC_FI_REV_ID, RDC_FI_TARGET_GRAPHICS_VERSION,
                    RDC_FI_NUM_OF_COMPUTE_UNITS, RDC_FI_UUID, RDC_FI_OAM_ID}) {
                SCOPED_TRACE("GPU " + std::to_string(gpu) + " partition " + std::to_string(p) +
                             " field " + std::to_string(field));
                rdc_field_value listed = dirty_value();
                rdc_field_value instance = dirty_value();
                const rdc_status_t want = fetcher.fetch_smi_field(gpu * parts + p, field, &listed);
                EXPECT_EQ(fetcher.fetch_smi_field(partition(gpu, p), field, &instance), want);
                EXPECT_EQ(instance.status, listed.status);
                EXPECT_EQ(instance.type, listed.type);
                if (listed.status != AMDSMI_STATUS_SUCCESS) {
                  continue;
                }
                if (listed.type == STRING) {
                  EXPECT_STREQ(instance.value.str, listed.value.str);
                } else {
                  EXPECT_EQ(instance.value.l_int, listed.value.l_int);
                }
              }
            }
          }
          rdc_field_value name = dirty_value();
          ASSERT_EQ(fetcher.fetch_smi_field(partition(1, 0), RDC_FI_DEV_NAME, &name), RDC_ST_OK);
          EXPECT_STREQ(name.value.str, "Fake AMD Instinct GPU 1");
        });
  }
}

// When the partition count cannot be read, a GPU counts as one partition (as for its
// clocks): fetch_smi_field() reads nothing for the partitions past it, whatever the
// field.
TEST(FieldStatus, PartitionsPastThePartitionCountReadNothing) {
  with_armed_fake(
      "count",
      {{"RDC_FAKE_GPUS", "1"},
       {"RDC_FAKE_PARTITIONS", "4"},
       {"RDC_FAKE_FAIL",
        "amdsmi_get_gpu_accelerator_partition_profile=AMDSMI_STATUS_NOT_SUPPORTED"}},
      [](RdcMetricFetcherImpl& fetcher, const std::function<void()>& arm) {
        rdc_field_value value = dirty_value();
        ASSERT_EQ(fetcher.fetch_smi_field(partition(0, 1), RDC_FI_GPU_MEMORY_TOTAL, &value),
                  RDC_ST_OK);
        arm();
        uint16_t count = 0;
        ASSERT_EQ(amd::rdc::get_num_partition(partition(0, 1), &count), AMDSMI_STATUS_SUCCESS);
        ASSERT_EQ(count, 1);
        for (rdc_field_t field : {RDC_FI_GPU_MEMORY_TOTAL, RDC_FI_GPU_MEMORY_USAGE, RDC_FI_GPU_UTIL,
                                  RDC_FI_GPU_MM_DEC_UTIL, RDC_FI_DEV_NAME, RDC_FI_UUID}) {
          SCOPED_TRACE("field " + std::to_string(field));
          value = dirty_value();
          EXPECT_NE(fetcher.fetch_smi_field(partition(0, 1), field, &value), RDC_ST_OK);
          EXPECT_EQ(value.status, static_cast<int>(RDC_ST_NO_DATA));
        }
        value = dirty_value();
        EXPECT_EQ(fetcher.fetch_smi_field(partition(0, 0), RDC_FI_GPU_MEMORY_TOTAL, &value),
                  RDC_ST_OK);
        value = dirty_value();
        EXPECT_EQ(fetcher.fetch_smi_field(partition(0, 0), RDC_FI_DEV_NAME, &value), RDC_ST_OK);
      });
}

// The record for a field that no telemetry module reads is defined throughout, whatever
// the stack held.
TEST(FieldStatus, AFieldNoModuleReadsGetsADefinedRecord) {
  amd::rdc::RdcTelemetryModule module({});
  std::vector<rdc_gpu_field_value_t> records;
  rdc_field_value_f record = [](rdc_gpu_field_value_t* values, uint32_t count,
                                void* user_data) -> rdc_status_t {
    auto* out = static_cast<std::vector<rdc_gpu_field_value_t>*>(user_data);
    out->insert(out->end(), values, values + count);
    return RDC_ST_OK;
  };
  rdc_gpu_field_t field = {0, RDC_FI_GPU_TEMP};
  dirty_stack(0xA5);
  ASSERT_TRUE(shows_dirt(0xA5)) << "this build leaves no dirt in a new frame";
  dirty_stack(0xA5);
  ASSERT_EQ(module.rdc_telemetry_fields_value_get(&field, 1, record, &records), RDC_ST_OK);
  ASSERT_EQ(records.size(), 1u);
  const rdc_field_value& value = records[0].field_value;
  EXPECT_EQ(value.field_id, RDC_FI_GPU_TEMP);
  EXPECT_EQ(value.status, static_cast<int>(RDC_ST_NOT_SUPPORTED));
  EXPECT_EQ(value.type, INTEGER);
  EXPECT_EQ(value.ts, 0u);
  EXPECT_EQ(value.value.l_int, 0);
}

// An instance profile names the resource it describes, for a GPU and for a partition.
TEST(FieldStatus, AnInstanceProfileNamesItsResource) {
  with_fake({{"RDC_FAKE_GPUS", "1"}, {"RDC_FAKE_PARTITIONS", "2"}}, [](RdcMetricFetcherImpl&) {
    amd::rdc::RdcPartitionImpl partitions;
    for (rdc_instance_resource_type_t type : {RDC_ACCELERATOR_XCC, RDC_ACCELERATOR_DECODER,
                                              RDC_ACCELERATOR_DMA, RDC_ACCELERATOR_JPEG}) {
      for (uint32_t entity : {0u, partition(0, 1)}) {
        SCOPED_TRACE("resource " + std::to_string(type) + " of " + std::to_string(entity));
        rdc_resource_profile_t profile;
        memset(&profile, 0xA5, sizeof(profile));
        ASSERT_EQ(partitions.rdc_instance_profile_get_impl(entity, type, &profile), RDC_ST_OK);
        EXPECT_EQ(profile.resource_type, type);
      }
    }
  });
}

// rdc_instance_profile_get_impl() with a resource type as a C caller can pass it: the value is
// copied into the enum's bytes. Loading a value outside the enum is undefined, here as in such a
// caller, so UBSan's enum check is off for this call.
__attribute__((no_sanitize("enum"))) rdc_status_t profile_of_type(
    amd::rdc::RdcPartitionImpl& partitions, int32_t value, rdc_resource_profile_t* profile) {
  rdc_instance_resource_type_t type;
  static_assert(sizeof(type) == sizeof(value), "a 32-bit enum");
  memcpy(&type, &value, sizeof(type));
  return partitions.rdc_instance_profile_get_impl(0, type, profile);
}

// The DMA and JPEG engines of a GPU and of a partition, as AMD SMI's partition profiles list
// them: RDC returned RDC_ST_NOT_SUPPORTED for both. The fake GPU has no video encoder, a
// resource type RDC does not define is a bad parameter.
TEST(FieldStatus, AnInstanceProfileCountsDmaAndJpegEngines) {
  with_fake({{"RDC_FAKE_GPUS", "1"}, {"RDC_FAKE_PARTITIONS", "2"}}, [](RdcMetricFetcherImpl&) {
    amd::rdc::RdcPartitionImpl partitions;
    // The GPU (profile 0: SPX) and a partition of the active profile (2 partitions).
    for (const auto& want : {std::make_tuple(0u, RDC_ACCELERATOR_DMA, 16u),
                             std::make_tuple(0u, RDC_ACCELERATOR_JPEG, 32u),
                             std::make_tuple(partition(0, 1), RDC_ACCELERATOR_DMA, 8u),
                             std::make_tuple(partition(0, 1), RDC_ACCELERATOR_JPEG, 16u)}) {
      SCOPED_TRACE("resource " + std::to_string(std::get<1>(want)) + " of " +
                   std::to_string(std::get<0>(want)));
      rdc_resource_profile_t profile;
      memset(&profile, 0xA5, sizeof(profile));
      ASSERT_EQ(
          partitions.rdc_instance_profile_get_impl(std::get<0>(want), std::get<1>(want), &profile),
          RDC_ST_OK);
      EXPECT_EQ(profile.resource_type, std::get<1>(want));
      EXPECT_EQ(profile.partition_resource, std::get<2>(want));
      EXPECT_EQ(profile.num_partitions_share_resource, 1u);
    }
    rdc_resource_profile_t profile;
    memset(&profile, 0xA5, sizeof(profile));
    EXPECT_EQ(partitions.rdc_instance_profile_get_impl(0, RDC_ACCELERATOR_ENCODER, &profile),
              RDC_ST_NOT_SUPPORTED);
    EXPECT_EQ(profile.partition_resource, 0u);
    for (int32_t undefined : {-1, static_cast<int32_t>(RDC_ACCELERATOR_RESOURCE_MAX), 1000}) {
      rdc_resource_profile_t untouched;
      memset(&profile, 0xA5, sizeof(profile));
      memset(&untouched, 0xA5, sizeof(untouched));
      EXPECT_EQ(profile_of_type(partitions, undefined, &profile), RDC_ST_BAD_PARAMETER)
          << undefined;
      EXPECT_EQ(memcmp(&profile, &untouched, sizeof(profile)), 0) << undefined;
    }
  });
}

// A file path unique to this process, for an RDC_FAKE_LOG file.
std::string log_path(const std::string& name) {
  return ::testing::TempDir() + "rdc_field_status_" + name + "_" + std::to_string(getpid());
}

// The calls of api in an RDC_FAKE_LOG file: one line each, "api gpu", plus " !" when a
// rule failed the call.
int calls(const std::string& log, const std::string& api) {
  std::ifstream in(log);
  int count = 0;
  for (std::string line; std::getline(in, line);) {
    if (line.compare(0, api.size() + 1, api + " ") == 0) ++count;
  }
  return count;
}

// A bulk fetch reads a GPU's three PCIe counts from one gpu_metrics read, where a fetch of
// each reads it once per count. It leaves out the counts amd-smi cannot read (UINT32_MAX,
// GPU 1 here), which fetch_smi_field() reports as not supported. In one read, the fake's
// counts of NAKs sent, NAKs received and link recoveries are as 1 to 2 to 3, in 32 bits.
TEST(FieldStatus, TheBulkFetchReadsAGpusPcieCountsFromOneMetricsRead) {
  const std::string log = log_path("bulk_pcie");
  unlink(log.c_str());
  with_logged_fake(
      log, {{"RDC_FAKE_GPUS", "2"}, {"RDC_FAKE_SENTINEL", "amdsmi_get_gpu_metrics_info@1"}},
      [&log](RdcMetricFetcherImpl& fetcher) {
        std::vector<rdc_gpu_field_t> fields;
        for (uint32_t gpu : {0u, 1u}) {
          for (rdc_field_t field : {RDC_FI_PCIE_NAK_SENT_COUNT_ACC, RDC_FI_PCIE_NAK_RCVD_COUNT_ACC,
                                    RDC_FI_PCIE_LC_PERF_OTHER_END_RECOVERY}) {
            fields.push_back({gpu, field});
          }
        }
        std::vector<rdc_gpu_field_value_t> results;
        // The fake's counts grow every 10 ms from its start.
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        const int before = calls(log, "amdsmi_get_gpu_metrics_info");
        ASSERT_EQ(fetcher.bulk_fetch_smi_fields(fields.data(), static_cast<uint32_t>(fields.size()),
                                                results),
                  RDC_ST_OK);
        EXPECT_EQ(calls(log, "amdsmi_get_gpu_metrics_info") - before, 2);  // one per GPU
        std::map<rdc_field_t, int64_t> gpu0;
        for (const auto& v : results) {
          EXPECT_EQ(v.gpu_index, 0u) << "field " << v.field_value.field_id;
          EXPECT_EQ(v.field_value.status, RDC_ST_OK);
          gpu0[v.field_value.field_id] = v.field_value.value.l_int;
        }
        ASSERT_EQ(gpu0.size(), 3u);
        const uint32_t sent = static_cast<uint32_t>(gpu0[RDC_FI_PCIE_NAK_SENT_COUNT_ACC]);
        ASSERT_GT(sent, 0u);
        EXPECT_EQ(gpu0[RDC_FI_PCIE_NAK_RCVD_COUNT_ACC], static_cast<int64_t>(uint32_t{2} * sent));
        EXPECT_EQ(gpu0[RDC_FI_PCIE_LC_PERF_OTHER_END_RECOVERY],
                  static_cast<int64_t>(uint32_t{3} * sent));
      });
  unlink(log.c_str());
}

// Whether a GPU alone on its socket is one partition of a split GPU takes AMD SMI reads (its KFD
// partition ID, then its partition count) that give the same answer until its partition mode
// changes. Its first read of GPU_UTIL makes them; the next reads keep the answer until the GPU
// table is listed again. A GPU whose socket has another slot is a partition without them. A split
// GPU's partition reads its own metrics for GPU_UTIL, and another GPU does not.
TEST(FieldStatus, AGpuAloneOnItsSocketAsksWhetherItIsSplitOncePerGpuTable) {
  const std::string busy = "100,100,100,100,0,0,0,0";
  const struct {
    const char* what;
    Knobs knobs;
    bool alone;    // GPU 0 is alone on its socket
    bool split;    // and reads its own partition metrics
    int64_t util;  // its GPU_UTIL
  } cases[] = {
      {"not partitionable",
       {{"RDC_FAKE_GPUS", "1"}, {"RDC_FAKE_XCC_BUSY", busy}},
       true,
       false,
       Gpu0::GFX_ACTIVITY_PCT},
      {"SPX",
       {{"RDC_FAKE_GPUS", "1"}, {"RDC_FAKE_PARTITIONS", "1"}, {"RDC_FAKE_XCC_BUSY", busy}},
       true,
       false,
       Gpu0::GFX_ACTIVITY_PCT},
      {"the only visible partition, partition 0",
       {{"RDC_FAKE_GPUS", "1"},
        {"RDC_FAKE_PARTITIONS", "2"},
        {"RDC_FAKE_LISTED", "1"},
        {"RDC_FAKE_LISTED_FROM", "0"},
        {"RDC_FAKE_XCC_BUSY", busy}},
       true,
       true,
       100},
      {"the only visible partition, partition 1",
       {{"RDC_FAKE_GPUS", "1"},
        {"RDC_FAKE_PARTITIONS", "2"},
        {"RDC_FAKE_LISTED", "1"},
        {"RDC_FAKE_LISTED_FROM", "1"},
        {"RDC_FAKE_XCC_BUSY", busy}},
       true,
       true,
       0},
      {"both partitions listed",
       {{"RDC_FAKE_GPUS", "1"}, {"RDC_FAKE_PARTITIONS", "2"}, {"RDC_FAKE_XCC_BUSY", busy}},
       false,
       true,
       100},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.what);
    const std::string log = log_path("split_once");
    unlink(log.c_str());
    with_logged_fake(log, c.knobs, [&log, &c](RdcMetricFetcherImpl& fetcher) {
      ASSERT_EQ(amd::rdc::get_flat_gpu_table()->size(), c.alone ? 1u : 2u);
      const auto asks = [&log] {
        return calls(log, "amdsmi_get_gpu_kfd_info") +
               calls(log, "amdsmi_get_gpu_accelerator_partition_profile");
      };
      const auto read = [&log, &c, &fetcher] {
        const int own_reads = calls(log, "amdsmi_get_gpu_partition_metrics_info");
        rdc_field_value value = dirty_value();
        ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_FI_GPU_UTIL, &value), RDC_ST_OK);
        EXPECT_EQ(value.value.l_int, c.util);
        EXPECT_EQ(calls(log, "amdsmi_get_gpu_partition_metrics_info"),
                  own_reads + (c.split ? 1 : 0));
      };
      const int before = asks();
      read();
      const int first = asks();
      EXPECT_EQ(first > before, c.alone);
      read();
      read();
      EXPECT_EQ(asks(), first);
      amd::rdc::reset_flat_gpu_table();
      read();
      EXPECT_EQ(asks() > first, c.alone);
    });
    unlink(log.c_str());
  }
}

// A read of whether a GPU is split that fails gives no answer: the GPU reads GPU_UTIL as one that
// is not split, the whole GPU's activity here, and its next read asks again. A failed read of the
// KFD partition ID leaves the partition count to tell. The fake lists only partition 0 of a split
// GPU.
TEST(FieldStatus, AFailedReadOfWhetherAGpuIsSplitIsMadeAgain) {
  const char* kfd = "amdsmi_get_gpu_kfd_info";
  const char* profile = "amdsmi_get_gpu_accelerator_partition_profile";
  const Knobs partition0 = {{"RDC_FAKE_GPUS", "1"},
                            {"RDC_FAKE_PARTITIONS", "2"},
                            {"RDC_FAKE_LISTED", "1"},
                            {"RDC_FAKE_LISTED_FROM", "0"},
                            {"RDC_FAKE_XCC_BUSY", "100,100,100,100,0,0,0,0"}};
  const std::string log = log_path("split_failed");
  const auto read = [](RdcMetricFetcherImpl& fetcher) {
    rdc_field_value value = dirty_value();
    EXPECT_EQ(fetcher.fetch_smi_field(0, RDC_FI_GPU_UTIL, &value), RDC_ST_OK);
    return value.value.l_int;
  };
  Knobs count_fails = partition0;
  count_fails.emplace_back("RDC_FAKE_FAIL_ONCE", profile);
  unlink(log.c_str());
  with_logged_fake(log, count_fails, [&](RdcMetricFetcherImpl& fetcher) {
    EXPECT_EQ(read(fetcher), Gpu0::GFX_ACTIVITY_PCT);
    ASSERT_EQ(calls(log, profile), 1);
    EXPECT_EQ(read(fetcher), 100);
    EXPECT_EQ(read(fetcher), 100);
    EXPECT_EQ(calls(log, profile), 2);
  });
  Knobs id_fails = partition0;
  id_fails.emplace_back("RDC_FAKE_FAIL_ONCE", kfd);
  unlink(log.c_str());
  with_logged_fake(log, id_fails, [&](RdcMetricFetcherImpl& fetcher) {
    EXPECT_EQ(read(fetcher), 100);
    EXPECT_EQ(read(fetcher), 100);
    EXPECT_EQ(calls(log, kfd), 1);
    EXPECT_EQ(calls(log, profile), 1);
  });
  unlink(log.c_str());
}

// A process uses the GPUs that AMD SMI places it on (the fake runs process 1000 + i on GPU
// i % RDC_FAKE_GPUS). The fake reports a process it does not run as not found (AMD SMI places
// one that ended on no GPU). Where AMD SMI cannot tell, or for GPUs it does not have, neither can
// the fetcher.
TEST(FieldStatus, AProcessUsesTheGpusThatAmdSmiPlacesItOn) {
  with_fake({{"RDC_FAKE_GPUS", "4"}, {"RDC_FAKE_PROCS", "4"}}, [](RdcMetricFetcherImpl& fetcher) {
    const std::string link = pid_namespace_link("host");
    fetcher.set_pid_namespace_link(link);
    bool uses = false;
    EXPECT_EQ(fetcher.process_uses_gpus(1001, {1}, &uses), RDC_ST_OK);
    EXPECT_TRUE(uses);
    EXPECT_EQ(fetcher.process_uses_gpus(1001, {0, 2, 3}, &uses), RDC_ST_OK);
    EXPECT_FALSE(uses);
    EXPECT_EQ(fetcher.process_uses_gpus(1003, {2, 3}, &uses), RDC_ST_OK);
    EXPECT_TRUE(uses);
    EXPECT_EQ(fetcher.process_uses_gpus(5000, {0, 1, 2, 3}, &uses), RDC_ST_NOT_FOUND);
    EXPECT_EQ(fetcher.process_uses_gpus(1001, {99}, &uses), RDC_ST_NOT_SUPPORTED);
    // With some of the GPUs in the table, the process uses none of the others.
    EXPECT_EQ(fetcher.process_uses_gpus(1001, {1, 99}, &uses), RDC_ST_OK);
    EXPECT_TRUE(uses);
    EXPECT_EQ(fetcher.process_uses_gpus(1001, {0, 99}, &uses), RDC_ST_OK);
    EXPECT_FALSE(uses);
    unlink(link.c_str());
  });
  with_fake({{"RDC_FAKE_GPUS", "4"},
             {"RDC_FAKE_PROCS", "4"},
             {"RDC_FAKE_FAIL", "amdsmi_get_gpu_compute_process_gpus=AMDSMI_STATUS_NOT_SUPPORTED"}},
            [](RdcMetricFetcherImpl& fetcher) {
              const std::string link = pid_namespace_link("host");
              fetcher.set_pid_namespace_link(link);
              bool uses = false;
              EXPECT_EQ(fetcher.process_uses_gpus(1001, {1}, &uses), RDC_ST_NOT_SUPPORTED);
              unlink(link.c_str());
            });
  // A list without room for every GPU of the process cannot tell for GPUs that it does not name.
  // Here the fake fails the call without writing the list, whose zeros name GPU 0.
  with_fake({{"RDC_FAKE_GPUS", "4"},
             {"RDC_FAKE_PROCS", "4"},
             {"RDC_FAKE_FAIL", "amdsmi_get_gpu_compute_process_gpus=" +
                                   std::to_string(AMDSMI_STATUS_INSUFFICIENT_SIZE)}},
            [](RdcMetricFetcherImpl& fetcher) {
              const std::string link = pid_namespace_link("host");
              fetcher.set_pid_namespace_link(link);
              bool uses = false;
              EXPECT_EQ(fetcher.process_uses_gpus(1001, {0}, &uses), RDC_ST_OK);
              EXPECT_TRUE(uses);
              EXPECT_EQ(fetcher.process_uses_gpus(1001, {1}, &uses), RDC_ST_NOT_SUPPORTED);
              unlink(link.c_str());
            });
}

// The process events name a process by its ID in the host's PID namespace, which AMD SMI does not
// read in another one, as in a container without the host's process IDs: there the fetcher cannot
// tell which GPUs a process uses.
TEST(FieldStatus, NoProcessIsPlacedFromAnotherPidNamespace) {
  with_fake({{"RDC_FAKE_GPUS", "4"}, {"RDC_FAKE_PROCS", "4"}}, [](RdcMetricFetcherImpl& fetcher) {
    const std::string link = pid_namespace_link("other", "pid:[4026532001]");
    fetcher.set_pid_namespace_link(link);
    bool uses = false;
    EXPECT_EQ(fetcher.process_uses_gpus(1001, {1}, &uses), RDC_ST_NOT_SUPPORTED);
    unlink(link.c_str());
  });
}

// The process events name the thread that opened the GPU. The fetcher gives the process that a
// thread runs in: this test's for another of its threads, and the ID itself for a thread that
// has ended, or in another PID namespace, whose /proc does not name the host's threads.
TEST(FieldStatus, AThreadRunsInItsProcess) {
  with_fake({{"RDC_FAKE_GPUS", "1"}}, [](RdcMetricFetcherImpl& fetcher) {
    std::mutex mutex;
    std::condition_variable changed;
    uint32_t thread = 0;
    bool done = false;
    std::thread other([&] {
      std::unique_lock<std::mutex> lock(mutex);
      thread = thread_id();
      changed.notify_all();
      changed.wait(lock, [&] { return done; });
    });
    {
      std::unique_lock<std::mutex> lock(mutex);
      changed.wait(lock, [&] { return thread != 0; });
    }
    const uint32_t self = static_cast<uint32_t>(getpid());
    EXPECT_NE(thread, self);
    const std::string host = pid_namespace_link("host");
    fetcher.set_pid_namespace_link(host);
    EXPECT_EQ(fetcher.process_of_thread(thread), self);
    EXPECT_EQ(fetcher.process_of_thread(self), self);
    const std::string elsewhere = pid_namespace_link("other", "pid:[4026532001]");
    fetcher.set_pid_namespace_link(elsewhere);
    EXPECT_EQ(fetcher.process_of_thread(thread), thread);
    {
      std::lock_guard<std::mutex> lock(mutex);
      done = true;
    }
    changed.notify_all();
    other.join();
    fetcher.set_pid_namespace_link(host);
    // /proc can still list a thread for a moment after its join.
    for (int i = 0; i < 5000 && fetcher.process_of_thread(thread) != thread; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(fetcher.process_of_thread(thread), thread);
    unlink(host.c_str());
    unlink(elsewhere.c_str());
  });
}

// Each GPU keeps its own answer. GPU 0 is the only visible partition of a split GPU; GPU 1, the
// only visible partition of the other GPU, reads as a GPU AMD SMI cannot partition.
TEST(FieldStatus, EachGpuKeepsItsOwnAnswerToWhetherItIsSplit) {
  with_fake({{"RDC_FAKE_GPUS", "2"},
             {"RDC_FAKE_PARTITIONS", "2"},
             {"RDC_FAKE_LISTED", "1"},
             {"RDC_FAKE_XCC_BUSY", "100,100,100,100,0,0,0,0"},
             {"RDC_FAKE_FAIL",
              "amdsmi_get_gpu_accelerator_partition_profile@2=AMDSMI_STATUS_NOT_SUPPORTED"}},
            [](RdcMetricFetcherImpl& fetcher) {
              ASSERT_EQ(amd::rdc::get_flat_gpu_table()->size(), 2u);
              amdsmi_engine_usage_t usage = {};
              ASSERT_EQ(amdsmi_get_gpu_activity(handle_of(1), &usage), AMDSMI_STATUS_SUCCESS);
              ASSERT_NE(usage.gfx_activity, 100u);
              for (int round = 0; round < 2; ++round) {
                for (uint32_t gpu : {0u, 1u}) {
                  SCOPED_TRACE("GPU " + std::to_string(gpu) + ", read " + std::to_string(round));
                  rdc_field_value value = dirty_value();
                  ASSERT_EQ(fetcher.fetch_smi_field(gpu, RDC_FI_GPU_UTIL, &value), RDC_ST_OK);
                  EXPECT_EQ(value.value.l_int,
                            gpu == 0 ? 100 : static_cast<int64_t>(usage.gfx_activity));
                }
              }
            });
}

// A GPU's violation status takes AMD SMI about 100 ms to read. One read of the watched fields
// reads it once per GPU for all of its throttle fields; before, it was read once per field.
// Reads three throttle health fields and the temperature of GPUs 0 and 1 in one pass, as an
// update does.
std::vector<rdc_gpu_field_value_t> read_throttle_fields(RdcMetricFetcherImpl& fetcher) {
  amd::rdc::RdcMetricFetcherPtr mf(&fetcher, [](amd::rdc::RdcMetricFetcher*) {});
  amd::rdc::RdcSmiLib lib(mf);
  std::vector<rdc_gpu_field_t> fields;
  for (uint32_t gpu : {0u, 1u}) {
    for (rdc_field_t field : {RDC_HEALTH_POWER_THROTTLE_TIME, RDC_HEALTH_THERMAL_THROTTLE_TIME,
                              RDC_FI_GPU_TEMP, RDC_HEALTH_VIOLATION_COUNTER}) {
      fields.push_back({gpu, field});
    }
  }
  std::vector<rdc_gpu_field_value_t> got;
  const rdc_field_value_f collect = [](rdc_gpu_field_value_t* values, uint32_t count, void* out) {
    auto* all = static_cast<std::vector<rdc_gpu_field_value_t>*>(out);
    all->insert(all->end(), values, values + count);
    return RDC_ST_OK;
  };
  EXPECT_EQ(lib.rdc_telemetry_fields_value_get(fields.data(), static_cast<uint32_t>(fields.size()),
                                               collect, &got),
            RDC_ST_OK);
  EXPECT_EQ(got.size(), fields.size());
  return got;
}

TEST(FieldStatus, AReadOfTheWatchedFieldsReadsTheViolationStatusOfAGpuOnce) {
  const std::string log = log_path("violation_pass");
  unlink(log.c_str());
  with_logged_fake(log, {{"RDC_FAKE_GPUS", "2"}}, [&log](RdcMetricFetcherImpl& fetcher) {
    for (const auto& v : read_throttle_fields(fetcher)) {
      EXPECT_EQ(v.field_value.status, RDC_ST_OK)
          << "GPU " << v.gpu_index << " field " << v.field_value.field_id;
      if (v.field_value.field_id == RDC_HEALTH_VIOLATION_COUNTER) {
        EXPECT_GT(v.field_value.value.l_int, 0) << "GPU " << v.gpu_index;
      }
    }
    EXPECT_EQ(calls(log, "amdsmi_get_violation_status"), 2);  // one per GPU

    // The next read reads it again, and so does a field read on its own.
    read_throttle_fields(fetcher);
    EXPECT_EQ(calls(log, "amdsmi_get_violation_status"), 4);
    rdc_field_value value = {};
    EXPECT_EQ(fetcher.fetch_smi_field(0, RDC_HEALTH_VIOLATION_COUNTER, &value), RDC_ST_OK);
    EXPECT_EQ(fetcher.fetch_smi_field(0, RDC_HEALTH_POWER_THROTTLE_TIME, &value), RDC_ST_OK);
    EXPECT_EQ(calls(log, "amdsmi_get_violation_status"), 6);

    // A pass begun inside another replaces it.
    fetcher.begin_pass();
    EXPECT_EQ(fetcher.fetch_smi_field(0, RDC_HEALTH_VIOLATION_COUNTER, &value), RDC_ST_OK);
    fetcher.begin_pass();
    EXPECT_EQ(fetcher.fetch_smi_field(0, RDC_HEALTH_VIOLATION_COUNTER, &value), RDC_ST_OK);
    fetcher.end_pass();
    EXPECT_EQ(calls(log, "amdsmi_get_violation_status"), 8);
  });
  unlink(log.c_str());
}

// A GPU whose violation status fails is also read once per pass: its throttle fields fail, and
// those of the other GPU do not.
TEST(FieldStatus, AFailedViolationStatusIsReadOncePerPass) {
  const std::string log = log_path("violation_fail");
  unlink(log.c_str());
  with_logged_fake(log,
                   {{"RDC_FAKE_GPUS", "2"},
                    {"RDC_FAKE_FAIL", "amdsmi_get_violation_status@0=AMDSMI_STATUS_NOT_SUPPORTED"}},
                   [&log](RdcMetricFetcherImpl& fetcher) {
                     for (const auto& v : read_throttle_fields(fetcher)) {
                       const bool fails =
                           v.gpu_index == 0 && v.field_value.field_id != RDC_FI_GPU_TEMP;
                       EXPECT_EQ(v.field_value.status != RDC_ST_OK, fails)
                           << "GPU " << v.gpu_index << " field " << v.field_value.field_id;
                     }
                     EXPECT_EQ(calls(log, "amdsmi_get_violation_status"), 2);
                   });
  unlink(log.c_str());
}

// A pass belongs to the fetcher that began it: another fetcher on the same thread reads the
// violation status itself.
TEST(FieldStatus, APassBelongsToTheFetcherThatBeganIt) {
  const std::string log = log_path("violation_fetcher");
  unlink(log.c_str());
  with_logged_fake(log, {{"RDC_FAKE_GPUS", "2"}}, [&log](RdcMetricFetcherImpl& fetcher) {
    RdcMetricFetcherImpl other;
    fetcher.begin_pass();
    rdc_field_value value = {};
    EXPECT_EQ(other.fetch_smi_field(0, RDC_HEALTH_POWER_THROTTLE_TIME, &value), RDC_ST_OK);
    EXPECT_EQ(other.fetch_smi_field(0, RDC_HEALTH_THERMAL_THROTTLE_TIME, &value), RDC_ST_OK);
    other.end_pass();
    EXPECT_EQ(fetcher.fetch_smi_field(0, RDC_HEALTH_POWER_THROTTLE_TIME, &value), RDC_ST_OK);
    EXPECT_EQ(fetcher.fetch_smi_field(0, RDC_HEALTH_THERMAL_THROTTLE_TIME, &value), RDC_ST_OK);
    fetcher.end_pass();
    // Two reads of the other fetcher, then one for the pass, which its end_pass() did not end.
    EXPECT_EQ(calls(log, "amdsmi_get_violation_status"), 3);
  });
  unlink(log.c_str());
}

// When a second fetcher begins a pass on a thread in the first fetcher's pass, it replaces that
// pass: the first fetcher then reads the violation status once for each throttle health field.
TEST(FieldStatus, APassReplacesAnotherFetchersPass) {
  const std::string log = log_path("violation_two_passes");
  unlink(log.c_str());
  with_logged_fake(log, {{"RDC_FAKE_GPUS", "2"}}, [&log](RdcMetricFetcherImpl& fetcher) {
    RdcMetricFetcherImpl other;
    rdc_field_value value = {};
    fetcher.begin_pass();
    EXPECT_EQ(fetcher.fetch_smi_field(0, RDC_HEALTH_POWER_THROTTLE_TIME, &value), RDC_ST_OK);
    other.begin_pass();
    EXPECT_EQ(other.fetch_smi_field(0, RDC_HEALTH_POWER_THROTTLE_TIME, &value), RDC_ST_OK);
    EXPECT_EQ(other.fetch_smi_field(0, RDC_HEALTH_THERMAL_THROTTLE_TIME, &value), RDC_ST_OK);
    EXPECT_EQ(fetcher.fetch_smi_field(0, RDC_HEALTH_POWER_THROTTLE_TIME, &value), RDC_ST_OK);
    EXPECT_EQ(fetcher.fetch_smi_field(0, RDC_HEALTH_THERMAL_THROTTLE_TIME, &value), RDC_ST_OK);
    other.end_pass();
    fetcher.end_pass();
    // One read for the first fetcher's field, one for the second fetcher's two fields, then one
    // for each of the first fetcher's two fields.
    EXPECT_EQ(calls(log, "amdsmi_get_violation_status"), 4);
  });
  unlink(log.c_str());
}

// Runs in the new process of the death test below: the logger reads RDC_LOG once per process, when
// the process first reaches RDC_LOG, which this test process may already have done. A death test's
// process reports no failed EXPECT, so this one writes what it saw to stderr.
void check_line_of_a_pass_that_replaces_another_fetchers() {
  setenv("RDC_LOG", "DEBUG", 1);
  const std::string line = "Replacing another fetcher's pass on this thread";
  std::string same;
  std::string another;
  {
    RdcMetricFetcherImpl fetcher;
    RdcMetricFetcherImpl other;
    ::testing::internal::CaptureStdout();
    fetcher.begin_pass();
    fetcher.begin_pass();
    same = ::testing::internal::GetCapturedStdout();
    ::testing::internal::CaptureStdout();
    other.begin_pass();
    another = ::testing::internal::GetCapturedStdout();
    other.end_pass();
    fetcher.end_pass();
  }
  const bool ok = same.find(line) == std::string::npos &&
                  another.find(" DEBUG RdcMetricFetcherImpl.cc(") != std::string::npos &&
                  another.find(line) != std::string::npos;
  if (!ok) {
    fprintf(stderr,
            "a second pass of one fetcher wrote '%s'; a pass of another fetcher wrote '%s'\n",
            same.c_str(), another.c_str());
  }
  _exit(ok ? 0 : 1);
}

// At debug level, a pass that replaces another fetcher's pass is logged, and one that replaces a
// pass of the same fetcher is not.
TEST(FieldStatus, APassThatReplacesAnotherFetchersPassIsLogged) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(check_line_of_a_pass_that_replaces_another_fetchers(), ::testing::ExitedWithCode(0),
              "");
}

// A pass belongs to the thread that began it: another thread, such as a health check's, reads
// the violation status itself.
TEST(FieldStatus, APassIsNotSharedWithOtherThreads) {
  const std::string log = log_path("violation_thread");
  unlink(log.c_str());
  with_logged_fake(log, {{"RDC_FAKE_GPUS", "2"}}, [&log](RdcMetricFetcherImpl& fetcher) {
    fetcher.begin_pass();
    rdc_field_value value = {};
    EXPECT_EQ(fetcher.fetch_smi_field(0, RDC_HEALTH_POWER_THROTTLE_TIME, &value), RDC_ST_OK);
    EXPECT_EQ(fetcher.fetch_smi_field(0, RDC_HEALTH_THERMAL_THROTTLE_TIME, &value), RDC_ST_OK);
    EXPECT_EQ(calls(log, "amdsmi_get_violation_status"), 1);
    std::thread other([&fetcher] {
      rdc_field_value other_value = {};
      EXPECT_EQ(fetcher.fetch_smi_field(0, RDC_HEALTH_POWER_THROTTLE_TIME, &other_value),
                RDC_ST_OK);
    });
    other.join();
    fetcher.end_pass();
    EXPECT_EQ(calls(log, "amdsmi_get_violation_status"), 2);
  });
  unlink(log.c_str());
}

// A counter that fails to start is destroyed: the watch keeps no handle of it.
TEST(Counters, ACounterThatFailsToStartIsReleased) {
  if (!can_start_counters()) {
    GTEST_SKIP() << "creating an event counter takes CAP_DAC_OVERRIDE";
  }
  const std::string log = log_path("start_log");
  unlink(log.c_str());
  with_logged_fake(log,
                   {{"RDC_FAKE_FAIL", "amdsmi_gpu_control_counter=AMDSMI_STATUS_UNKNOWN_ERROR"}},
                   [&log](RdcMetricFetcherImpl& fetcher) {
                     for (rdc_field_t field : {RDC_EVNT_XGMI_0_NOP_TX, RDC_EVNT_XGMI_0_THRPUT}) {
                       EXPECT_EQ(fetcher.acquire_smi_handle({0, field}), RDC_ST_UNKNOWN_ERROR);
                     }
                     EXPECT_EQ(calls(log, "amdsmi_gpu_create_counter"), 2);
                     EXPECT_EQ(calls(log, "amdsmi_gpu_control_counter"), 2);  // the starts, no stop
                     EXPECT_EQ(calls(log, "amdsmi_gpu_destroy_counter"), 2);
                   });
  unlink(log.c_str());
}

// A counter that starts while RDC cannot drop CAP_DAC_OVERRIDE again is stopped and destroyed:
// the watch fails and keeps no handle of it.
TEST(Counters, ACounterThatStartsWithoutTheCapabilityDropIsReleased) {
  if (!can_start_counters()) {
    GTEST_SKIP() << "starting an event counter takes CAP_DAC_OVERRIDE";
  }
  const std::string log = log_path("drop_log");
  unlink(log.c_str());
  with_logged_fake(log, {}, [&log](RdcMetricFetcherImpl& fetcher) {
    g_fail_drop = true;
    EXPECT_EQ(fetcher.acquire_smi_handle({0, RDC_EVNT_XGMI_0_THRPUT}), RDC_ST_PERM_ERROR);
    EXPECT_FALSE(g_fail_drop) << "no drop of the capability failed";
    EXPECT_EQ(calls(log, "amdsmi_gpu_create_counter"), 1);
    EXPECT_EQ(calls(log, "amdsmi_gpu_control_counter"), 2);  // the start and the stop
    EXPECT_EQ(calls(log, "amdsmi_gpu_destroy_counter"), 1);
  });
  unlink(log.c_str());
}

// A counter that fails to stop is still destroyed, and the unwatch reports the stop.
TEST(Counters, ACounterThatFailsToStopIsReleased) {
  if (!can_start_counters()) {
    GTEST_SKIP() << "starting an event counter takes CAP_DAC_OVERRIDE";
  }
  const std::string log = log_path("stop_log");
  unlink(log.c_str());
  with_armed_fake(
      "stop_arm", {{"RDC_FAKE_FAIL", "amdsmi_gpu_control_counter=AMDSMI_STATUS_UNKNOWN_ERROR"}},
      [&log](RdcMetricFetcherImpl& fetcher, const std::function<void()>& arm) {
        ASSERT_EQ(fetcher.acquire_smi_handle({0, RDC_EVNT_XGMI_0_THRPUT}), RDC_ST_OK);
        arm();
        EXPECT_EQ(fetcher.delete_smi_handle({0, RDC_EVNT_XGMI_0_THRPUT}), RDC_ST_UNKNOWN_ERROR);
        EXPECT_EQ(calls(log, "amdsmi_gpu_create_counter"), 1);
        EXPECT_EQ(calls(log, "amdsmi_gpu_destroy_counter"), 1);
      },
      log);
  unlink(log.c_str());
}

// The unwatch of a counter reports the stop's failure, else the destroy's.
TEST(Counters, AnUnwatchReportsTheStopBeforeTheDestroy) {
  if (!can_start_counters()) {
    GTEST_SKIP() << "starting an event counter takes CAP_DAC_OVERRIDE";
  }
  const std::string stop = "amdsmi_gpu_control_counter=AMDSMI_STATUS_UNKNOWN_ERROR";
  const std::string destroy = "amdsmi_gpu_destroy_counter=AMDSMI_STATUS_NOT_SUPPORTED";
  const struct {
    const char* what;
    std::string rules;
    rdc_status_t expected;
  } cases[] = {
      {"the stop and the destroy fail", stop + "," + destroy, RDC_ST_UNKNOWN_ERROR},
      {"the destroy fails", destroy, RDC_ST_NOT_SUPPORTED},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.what);
    const std::string log = log_path("release_log");
    unlink(log.c_str());
    with_armed_fake(
        "release_arm", {{"RDC_FAKE_FAIL", c.rules}},
        [&log, &c](RdcMetricFetcherImpl& fetcher, const std::function<void()>& arm) {
          ASSERT_EQ(fetcher.acquire_smi_handle({0, RDC_EVNT_XGMI_0_THRPUT}), RDC_ST_OK);
          arm();
          EXPECT_EQ(fetcher.delete_smi_handle({0, RDC_EVNT_XGMI_0_THRPUT}), c.expected);
          EXPECT_EQ(calls(log, "amdsmi_gpu_destroy_counter"), 1);
        },
        log);
    unlink(log.c_str());
  }
}

// A counter read that fails gives no value: not the previous reading, nor what the read left
// in its output (RDC_FAKE_POISON fills a failed call's outputs with 0xA5 bytes).
TEST(Counters, AFailedCounterReadReportsNoValue) {
  if (!can_start_counters()) {
    GTEST_SKIP() << "starting an event counter takes CAP_DAC_OVERRIDE";
  }
  with_armed_fake("read_arm",
                  {{"RDC_FAKE_POISON", "1"},
                   {"RDC_FAKE_FAIL", "amdsmi_gpu_read_counter=AMDSMI_STATUS_UNKNOWN_ERROR"}},
                  [](RdcMetricFetcherImpl& fetcher, const std::function<void()>& arm) {
                    const std::vector<rdc_field_t> fields = {RDC_EVNT_XGMI_0_NOP_TX,
                                                             RDC_EVNT_XGMI_0_THRPUT};
                    for (rdc_field_t field : fields) {
                      ASSERT_EQ(fetcher.acquire_smi_handle({0, field}), RDC_ST_OK);
                    }
                    // The fake's counters count milliseconds.
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    for (rdc_field_t field : fields) {
                      rdc_field_value value = dirty_value();
                      ASSERT_EQ(fetcher.fetch_smi_field(0, field, &value), RDC_ST_OK);
                      ASSERT_GT(value.value.l_int, 0) << "field " << field;
                    }
                    arm();
                    for (rdc_field_t field : fields) {
                      SCOPED_TRACE("field " + std::to_string(field));
                      rdc_field_value value = dirty_value();
                      EXPECT_NE(fetcher.fetch_smi_field(0, field, &value), RDC_ST_OK);
                      EXPECT_EQ(value.status, static_cast<int>(RDC_ST_UNKNOWN_ERROR));
                      EXPECT_EQ(value.value.l_int, 0);
                    }
                  });
}

}  // namespace
