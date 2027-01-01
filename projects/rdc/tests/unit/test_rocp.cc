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

// The ROCp module in its two processes, without a GPU:
// - Rocp: its profiler (RdcRocpBase and its counter sampler), which runs in the helper process,
//   here in this process against the link-time fake of rocprofiler-sdk and HSA in
//   fake_rocprofiler.cc.
// - RocpHelper: its module API (RdcTelemetryLib.cc), the client of its helper process and
//   RdcRocpLib, which loads the module for each RDC handle, with the fake AMD SMI for the GPU
//   table. Their helper is rdc_rocp_test_helper, the helper's own sources with the same fake,
//   which the tests set up through the environment (fake_rocprofiler_env.cc), or this program
//   when a test needs a helper that breaks the protocol.
// - RocpProtocol: the messages between the two.
// The module, the fakes and the fake AMD SMI keep process-wide state, and the fake AMD SMI reads
// its knobs once per process, so each Rocp and RocpHelper case runs in a child process.

#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <linux/capability.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sched.h>
#include <signal.h>
#include <spawn.h>
#include <stdlib.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "fake_rocprofiler.h"
#include "rdc/rdc.h"
#include "rdc_lib/RdcLibraryLoader.h"
#include "rdc_lib/RdcTelemetryLibInterface.h"
#include "rdc_lib/impl/RdcRocpLib.h"
#include "rdc_lib/impl/SmiUtils.h"
#include "rdc_modules/rdc_rocp/RdcRocpBase.h"
#include "rdc_modules/rdc_rocp/RdcRocpFields.h"
#include "rdc_modules/rdc_rocp/RdcRocpHelperClient.h"
#include "rdc_modules/rdc_rocp/RdcRocpProtocol.h"

extern char** environ;

// The module's helper client, which rdc_module_init() makes (RdcTelemetryLib.cc).
extern std::shared_ptr<amd::rdc::RdcRocpHelperClient> rocp_p;

// The module's spawns call this definition, which calls glibc's: it counts the dup2 actions of a
// descriptor onto itself, which leave the descriptor close-on-exec with RHEL 8's glibc 2.28.
std::atomic<int> g_dup2_onto_itself{0};
extern "C" int posix_spawn_file_actions_adddup2(posix_spawn_file_actions_t* actions, int fd,
                                                int new_fd) noexcept {
  using Real = int (*)(posix_spawn_file_actions_t*, int, int);
  static const Real real =
      reinterpret_cast<Real>(dlsym(RTLD_NEXT, "posix_spawn_file_actions_adddup2"));
  if (fd == new_fd) ++g_dup2_onto_itself;
  return real(actions, fd, new_fd);
}

namespace {

namespace ipc = amd::rdc::rocp_ipc;
using Clock = std::chrono::steady_clock;
using std::chrono::milliseconds;

// The helper the module starts, the device its profiler would open, and how long the module
// waits for the helper: rdc_rocp_test_helper next to this program, unless a case names another
// ("" is a helper that is not installed), and /dev/null, which every user can open. Each case
// runs in a child process, so a case's settings end with it.
std::string g_helper;
std::string g_device;
amd::rdc::RdcRocpHelperClient::Timeouts g_timeouts;

std::string this_program() { return std::filesystem::canonical("/proc/self/exe").string(); }

// This program also stands in for a helper that breaks the protocol. Started by the module with
// RDC_TEST_BAD_HELPER in its environment, it serves the module's socket as that variable says and
// exits before any test runs:
//   silent       sends nothing
//   version      starts with a Hello of another version of the protocol
//   wrong-field  answers each read with a result of another field than it asked for
//   short        answers each read with one result fewer than it asked for
void serve_badly(const std::string& mode) {
  std::vector<uint8_t> packet;
  if (mode == "silent") {
    ipc::receive_packet(ipc::kHelperFd, -1, &packet);  // until the module stops it
    return;
  }
  ipc::Hello hello;
  hello.gpu_ids = {0x1000};  // the fake AMD SMI's GPU 0
  packet = ipc::encode(hello);
  if (mode == "version") {
    packet[4] = ipc::kVersion + 1;  // the version follows the magic
  }
  ipc::send_packet(ipc::kHelperFd, packet);
  while (ipc::receive_packet(ipc::kHelperFd, -1, &packet) == ipc::ReceiveStatus::kPacket) {
    ipc::Sample request;
    if (!ipc::decode(packet, &request)) return;
    ipc::SampleReply reply;
    for (const uint32_t field : request.fields) {
      ipc::FieldResult result;
      result.field_id = mode == "wrong-field" ? field + 1 : field;
      result.value.dbl = 1.0;
      reply.results.push_back(result);
    }
    if (mode == "short" && !reply.results.empty()) reply.results.pop_back();
    ipc::send_packet(ipc::kHelperFd, ipc::encode(reply));
  }
}

[[maybe_unused]] const bool g_served_badly = [] {
  const char* mode = getenv("RDC_TEST_BAD_HELPER");
  int type = 0;
  socklen_t length = sizeof(type);
  if (mode == nullptr || getsockopt(ipc::kHelperFd, SOL_SOCKET, SO_TYPE, &type, &length) != 0 ||
      type != SOCK_SEQPACKET) {
    return false;
  }
  serve_badly(mode);
  _exit(0);
}();

}  // namespace

namespace amd {
namespace rdc {

// RdcRocpLib loads librdc_rocp.so. Here the module is this program, which compiles the module's
// sources and exports them (ENABLE_EXPORTS): this link-time fake of librdc_bootstrap's loader
// opens the program instead.
rdc_status_t RdcLibraryLoader::load(const char* filename, int dlopen_flags) {
  std::lock_guard<std::mutex> guard(library_mutex_);
  libHandler_ = dlopen(nullptr, dlopen_flags);
  if (libHandler_ == nullptr) {
    return RDC_ST_FAIL_LOAD_MODULE;
  }
  filename_ = filename;
  return RDC_ST_OK;
}

// The module's own definitions of these are in RdcRocpHelperPath.cc, which the test does not
// compile.
std::string rocp_helper_path() { return g_helper; }
std::string rocp_helper_device() { return g_device; }
RdcRocpHelperClient::Timeouts rocp_helper_timeouts() { return g_timeouts; }

}  // namespace rdc
}  // namespace amd

namespace {

using amd::rdc::RdcRocpBase;
using rdc_fake_rocp::Call;

// The log of rdc_rocp_test_helper in the case that runs (RDC_FAKE_ROCP_LOG), in a directory of
// its own.
std::string g_log;

// Kills and reaps the processes left to this one, which reaps its descendants: the helpers of a
// case that ended before it stopped them, as one that failed.
void kill_leftovers() {
  std::ifstream children("/proc/self/task/" + std::to_string(getpid()) + "/children");
  for (pid_t pid = 0; children >> pid;) {
    kill(pid, SIGKILL);
    waitpid(pid, nullptr, 0);
  }
}

// How much slower this build runs than a plain one: RDC_TEST_TIME_FACTOR, which the sanitizer
// jobs set. The cases that check delays stretch them by it.
double time_factor() {
  const char* factor = getenv("RDC_TEST_TIME_FACTOR");
  return factor != nullptr ? std::max(1.0, atof(factor)) : 1.0;
}

milliseconds scaled(int64_t ms) { return milliseconds(static_cast<int64_t>(ms * time_factor())); }

// Runs body in a child process with an AMD SMI session over `gpus` fake GPUs and the fake
// profiler that config describes, in this process; the environment `env` adds is the helper's.
// The test fails unless the child exits 0; a failure of its own makes it exit 1, and a crash, or
// a case that takes more than 20 seconds (times RDC_TEST_TIME_FACTOR), shows as its signal in the
// wait status: the longest case takes about 5 seconds, and the runner's limit for the whole
// program (120 seconds, also times that factor) leaves room for a few cases that hang. This
// process then ends what the child left and removes the case's directory.
void in_child(uint32_t gpus, const rdc_fake_rocp::Config& config, const std::function<void()>& body,
              const std::map<std::string, std::string>& env = {}) {
  const ::testing::TestResult& result =
      *::testing::UnitTest::GetInstance()->current_test_info()->result();
  const int parts_before = result.total_part_count();
  static const bool reaper = prctl(PR_SET_CHILD_SUBREAPER, 1) == 0;
  EXPECT_TRUE(reaper) << strerror(errno);
  char dir[] = "/tmp/rdc_rocp_tests.XXXXXX";
  ASSERT_NE(mkdtemp(dir), nullptr) << strerror(errno);
  fflush(nullptr);
  const pid_t pid = fork();
  ASSERT_NE(pid, -1) << strerror(errno);
  if (pid == 0) {
    alarm(static_cast<unsigned>(20 * time_factor()));
    std::vector<std::string> inherited;
    for (char** e = environ; *e != nullptr; ++e) {
      if (strncmp(*e, "RDC_FAKE_", 9) == 0 || strncmp(*e, "RDC_TEST_BAD_HELPER", 19) == 0) {
        inherited.emplace_back(*e, strcspn(*e, "="));
      }
    }
    for (const auto& name : inherited) unsetenv(name.c_str());
    setenv("RDC_FAKE_GPUS", std::to_string(gpus).c_str(), 1);
    // The helper takes the metrics path from here instead of searching for the SDK.
    setenv("ROCPROFILER_METRICS_PATH", "/nonexistent", 1);
    unsetenv("RDC_DISABLE_ROCP");
    for (const auto& [name, value] : env) setenv(name.c_str(), value.c_str(), 1);
    g_log = std::string(dir) + "/helper.log";
    setenv("RDC_FAKE_ROCP_LOG", g_log.c_str(), 1);
    g_helper = std::filesystem::path(this_program()).parent_path() / "rdc_rocp_test_helper";
    g_device = "/dev/null";
    g_timeouts = {};
    g_timeouts.start = scaled(10000);
    g_timeouts.reply = scaled(10000);
    bool failed = false;
    try {
      amd::rdc::SmiSession session;
      rdc_fake_rocp::configure(config);
      body();
    } catch (const std::exception& e) {
      fprintf(stderr, "child threw: %s\n", e.what());
      failed = true;
    } catch (...) {
      fprintf(stderr, "child threw\n");
      failed = true;
    }
    for (int i = parts_before; i < result.total_part_count(); ++i) {
      failed = failed || result.GetTestPartResult(i).failed();
    }
    fflush(nullptr);
    _exit(failed ? 1 : 0);
  }
  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid) << strerror(errno);
  kill_leftovers();
  std::error_code ignored;
  std::filesystem::remove_all(dir, ignored);
  EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << "child wait status " << status;
}

// The lines of the helper's log of one kind ("start", "hsa_init" or "sample"), without the kind.
std::vector<std::string> logged(const std::string& kind) {
  std::vector<std::string> lines;
  std::ifstream log(g_log);
  for (std::string line; std::getline(log, line);) {
    if (line.compare(0, kind.size() + 1, kind + " ") == 0)
      lines.push_back(line.substr(kind.size() + 1));
  }
  return lines;
}

// One field of one agent through the bulk read: its return, the field's status and its value.
struct Read {
  rdc_status_t status = RDC_ST_UNKNOWN_ERROR;
  rdc_status_t field_status = RDC_ST_UNKNOWN_ERROR;
  double value = NAN;
};

Read bulk(RdcRocpBase& rocp, uint32_t agent, rdc_field_t field) {
  std::vector<rdc_field_value_data> values;
  std::vector<rdc_field_type_t> types;
  std::vector<rdc_status_t> statuses;
  Read r;
  r.status = rocp.rocp_lookup_bulk(agent, {field}, values, types, statuses);
  if (!statuses.empty()) r.field_status = statuses[0];
  if (!values.empty()) r.value = values[0].dbl;
  return r;
}

rdc_status_t lookup(RdcRocpBase& rocp, uint32_t agent, rdc_field_t field, double* value) {
  rdc_field_value_data data = {};
  rdc_field_type_t type = INTEGER;
  const rdc_status_t status = rocp.rocp_lookup(agent, field, &data, &type);
  *value = data.dbl;
  return status;
}

// The first lookup starts the profiler, and the profiler gives ROCr back its reference.
TEST(Rocp, TheFirstLookupStartsTheProfiler) {
  in_child(2, {}, [] {
    {
      RdcRocpBase rocp;
      double value = 0;
      ASSERT_EQ(lookup(rocp, 0, RDC_FI_PROF_ELAPSED_CYCLES, &value), RDC_ST_OK);
      EXPECT_EQ(value, rdc_fake_rocp::value_of(0, "GRBM_COUNT"));
    }
    EXPECT_EQ(rdc_fake_rocp::hsa_inits(), 1u);
    EXPECT_EQ(rdc_fake_rocp::hsa_shut_downs(), 1u);
  });
}

// A read whose sample fails gives no value, not the previous read's, which was another agent's.
TEST(Rocp, AFailedSampleGivesNoValueOfAnotherAgent) {
  rdc_fake_rocp::Config config;
  config.failures = {{Call::Sample, 1}};
  in_child(2, config, [] {
    RdcRocpBase rocp;
    ASSERT_EQ(bulk(rocp, 0, RDC_FI_PROF_ELAPSED_CYCLES).field_status, RDC_ST_OK);
    double value = 0;
    ASSERT_EQ(lookup(rocp, 0, RDC_FI_PROF_ELAPSED_CYCLES, &value), RDC_ST_OK);
    EXPECT_EQ(value, rdc_fake_rocp::value_of(0, "GRBM_COUNT"));
    EXPECT_EQ(lookup(rocp, 1, RDC_FI_PROF_ELAPSED_CYCLES, &value), RDC_ST_UNKNOWN_ERROR);
    EXPECT_EQ(bulk(rocp, 1, RDC_FI_PROF_ELAPSED_CYCLES).field_status, RDC_ST_UNKNOWN_ERROR);
    EXPECT_FALSE(rdc_fake_rocp::any_context_active());
  });
}

// With no GPU agent, reads fail; nothing dereferences a sampler that does not exist.
TEST(Rocp, NoGpuAgentFailsTheReads) {
  rdc_fake_rocp::Config config;
  config.agents = 0;
  in_child(2, config, [] {
    RdcRocpBase rocp;
    const Read r = bulk(rocp, 0, RDC_FI_PROF_ELAPSED_CYCLES);
    EXPECT_EQ(r.status, RDC_ST_NOT_SUPPORTED);
    EXPECT_EQ(r.field_status, RDC_ST_NOT_SUPPORTED);
    double value = 0;
    EXPECT_EQ(lookup(rocp, 0, RDC_FI_PROF_ELAPSED_CYCLES, &value), RDC_ST_NOT_SUPPORTED);
  });
}

// An agent index past the profiler's agents is a bad parameter, and nothing is sampled for it. The
// FLOPS percent fields read the agent's SIMDs per CU before anything else.
TEST(Rocp, AnAgentPastTheProfilersAgentsIsABadParameter) {
  in_child(2, {}, [] {
    RdcRocpBase rocp;
    const Read r = bulk(rocp, 2, RDC_FI_PROF_ELAPSED_CYCLES);
    EXPECT_EQ(r.status, RDC_ST_BAD_PARAMETER);
    EXPECT_EQ(r.field_status, RDC_ST_BAD_PARAMETER);
    const Read percent = bulk(rocp, 2, RDC_FI_PROF_EVAL_FLOPS_32_PERCENT);
    EXPECT_EQ(percent.status, RDC_ST_BAD_PARAMETER);
    EXPECT_EQ(percent.field_status, RDC_ST_BAD_PARAMETER);
    double value = 0;
    EXPECT_EQ(lookup(rocp, 2, RDC_FI_PROF_ELAPSED_CYCLES, &value), RDC_ST_BAD_PARAMETER);
    EXPECT_EQ(rdc_fake_rocp::calls(Call::Sample), 0u);
  });
}

// A stop that fails fails the read and leaves the context counting. A start of a context that
// counts changes nothing, so the next read stops it before it starts it: else it would sample
// the failed read's counter, GRBM_COUNT, for a field of another counter.
TEST(Rocp, AFailedStopFailsTheReadAndTheNextReadWorks) {
  rdc_fake_rocp::Config config;
  config.failures = {{Call::Stop, 0, 1, 1}};
  in_child(1, config, [] {
    RdcRocpBase rocp;
    EXPECT_EQ(bulk(rocp, 0, RDC_FI_PROF_ELAPSED_CYCLES).field_status, RDC_ST_UNKNOWN_ERROR);
    EXPECT_TRUE(rdc_fake_rocp::any_context_active());
    const Read r = bulk(rocp, 0, RDC_FI_PROF_ACTIVE_WAVES);
    EXPECT_EQ(r.field_status, RDC_ST_OK);
    EXPECT_EQ(r.value, rdc_fake_rocp::value_of(0, "SQ_WAVES"));
    EXPECT_FALSE(rdc_fake_rocp::any_context_active());
  });
}

// A start that fails fails the read, and the read stops the context that the failed start left
// active, so that nothing counts until the next read, which works.
TEST(Rocp, AFailedStartFailsTheReadAndTheNextReadWorks) {
  rdc_fake_rocp::Config config;
  config.failures = {{Call::Start, 0, 1, 1}};
  in_child(1, config, [] {
    RdcRocpBase rocp;
    EXPECT_EQ(bulk(rocp, 0, RDC_FI_PROF_ELAPSED_CYCLES).field_status, RDC_ST_UNKNOWN_ERROR);
    EXPECT_FALSE(rdc_fake_rocp::any_context_active());
    const Read r = bulk(rocp, 0, RDC_FI_PROF_ELAPSED_CYCLES);
    EXPECT_EQ(r.field_status, RDC_ST_OK);
    EXPECT_EQ(r.value, rdc_fake_rocp::value_of(0, "GRBM_COUNT"));
  });
}

// A counter whose size cannot be queried fails the read; the size is not taken from what the
// failed query left (the fake writes 3 instances where the counter has 1).
TEST(Rocp, AFailedCounterQueryFailsTheRead) {
  rdc_fake_rocp::Config config;
  config.failures = {{Call::CounterInfoV1}};
  in_child(1, config, [] {
    RdcRocpBase rocp;
    EXPECT_EQ(bulk(rocp, 0, RDC_FI_PROF_ELAPSED_CYCLES).field_status, RDC_ST_UNKNOWN_ERROR);
    double value = 0;
    EXPECT_EQ(lookup(rocp, 0, RDC_FI_PROF_ELAPSED_CYCLES, &value), RDC_ST_UNKNOWN_ERROR);
  });
}

// The FLOPS percent fields divide by the SIMDs per CU: a GPU that reports none has no value.
TEST(Rocp, FlopsPercentNeedsSimdsPerCu) {
  rdc_fake_rocp::Config config;
  config.simd_per_cu = 0;
  in_child(1, config, [] {
    RdcRocpBase rocp;
    const Read r = bulk(rocp, 0, RDC_FI_PROF_EVAL_FLOPS_32_PERCENT);
    EXPECT_EQ(r.status, RDC_ST_OK);
    EXPECT_EQ(r.field_status, RDC_ST_NOT_SUPPORTED);
    double value = 0;
    EXPECT_EQ(lookup(rocp, 0, RDC_FI_PROF_EVAL_FLOPS_32_PERCENT, &value), RDC_ST_NOT_SUPPORTED);
    // Its counter is not sampled for a value that would be thrown away.
    EXPECT_EQ(rdc_fake_rocp::calls(Call::Sample), 0u);
    EXPECT_EQ(rdc_fake_rocp::calls(Call::Start), 0u);
  });
  config.simd_per_cu = 4;
  in_child(1, config, [] {
    RdcRocpBase rocp;
    const Read r = bulk(rocp, 0, RDC_FI_PROF_EVAL_FLOPS_32_PERCENT);
    ASSERT_EQ(r.field_status, RDC_ST_OK);
    // The counter is already per SIMD cycle: over 256 / 4 operations per SIMD cycle.
    EXPECT_DOUBLE_EQ(r.value, rdc_fake_rocp::value_of(0, "RDC_OPS_32_PER_SIMDCYCLE") / 64.0);
  });
}

// A profiler whose hsa_init() fails fails every read with a status, throws nothing (nothing
// in the helper catches), does not try again, and gives back no reference it did not take.
TEST(Rocp, AProfilerThatFailsToStartReportsIt) {
  rdc_fake_rocp::Config config;
  config.failures = {{Call::HsaInit}};
  in_child(1, config, [] {
    {
      RdcRocpBase rocp;
      for (int i = 0; i < 2; ++i) {
        Read r;
        EXPECT_NO_THROW(r = bulk(rocp, 0, RDC_FI_PROF_ELAPSED_CYCLES));
        EXPECT_EQ(r.status, RDC_ST_FAIL_LOAD_MODULE);
        EXPECT_EQ(r.field_status, RDC_ST_FAIL_LOAD_MODULE);
        double value = 0;
        rdc_status_t status = RDC_ST_OK;
        EXPECT_NO_THROW(status = lookup(rocp, 0, RDC_FI_PROF_ELAPSED_CYCLES, &value));
        EXPECT_EQ(status, RDC_ST_FAIL_LOAD_MODULE);
      }
    }
    EXPECT_EQ(rdc_fake_rocp::calls(Call::HsaInit), 1u);
    EXPECT_EQ(rdc_fake_rocp::hsa_shut_downs(), 0u);
  });
}

// A profiler whose agents cannot be listed at its start (the SDK call fails, and the sampler's
// wrapper throws) fails the read with a status, throws nothing, and gives ROCr back the
// reference its hsa_init() took.
TEST(Rocp, AProfilerWhoseAgentsCannotBeListedReportsIt) {
  rdc_fake_rocp::Config config;
  config.failures = {{Call::QueryAgents, -1, 2}};  // the start's query, after tool_init()'s
  in_child(1, config, [] {
    {
      RdcRocpBase rocp;
      Read r;
      EXPECT_NO_THROW(r = bulk(rocp, 0, RDC_FI_PROF_ELAPSED_CYCLES));
      EXPECT_EQ(r.status, RDC_ST_FAIL_LOAD_MODULE);
      EXPECT_EQ(r.field_status, RDC_ST_FAIL_LOAD_MODULE);
    }
    EXPECT_EQ(rdc_fake_rocp::hsa_inits(), 1u);
    EXPECT_EQ(rdc_fake_rocp::hsa_shut_downs(), 1u);
  });
}

// A tool_init() that cannot list the agents (rocprofiler-sdk calls it from hsa_init()) throws
// nothing through hsa_init() and keeps no sampler, so the start finds none for the GPU.
TEST(Rocp, AToolInitThatCannotListTheAgentsThrowsNothing) {
  rdc_fake_rocp::Config config;
  config.failures = {{Call::QueryAgents, -1, 1, 1}};  // tool_init()'s query only
  in_child(1, config, [] {
    {
      RdcRocpBase rocp;
      Read r;
      EXPECT_NO_THROW(r = bulk(rocp, 0, RDC_FI_PROF_ELAPSED_CYCLES));
      EXPECT_EQ(r.status, RDC_ST_FAIL_LOAD_MODULE);
      EXPECT_EQ(r.field_status, RDC_ST_FAIL_LOAD_MODULE);
    }
    EXPECT_EQ(rdc_fake_rocp::hsa_inits(), 1u);
    EXPECT_EQ(rdc_fake_rocp::hsa_shut_downs(), 1u);
  });
}

// A tool_init() that makes the first GPU's sampler and cannot make the second's keeps neither,
// and the start fails: the profiler has no sampler for each GPU agent.
TEST(Rocp, AToolInitThatCannotMakeEverySamplerKeepsNone) {
  rdc_fake_rocp::Config config;
  config.agents = 2;
  config.failures = {{Call::CreateContext, -1, 2, 1}};  // the second sampler's context
  in_child(2, config, [] {
    RdcRocpBase rocp;
    Read r;
    EXPECT_NO_THROW(r = bulk(rocp, 0, RDC_FI_PROF_ELAPSED_CYCLES));
    EXPECT_EQ(r.status, RDC_ST_FAIL_LOAD_MODULE);
    EXPECT_TRUE(amd::rdc::CounterSampler::get_samplers().empty());
  });
}

// A later registration of the profiler, which rocprofiler-sdk does not make today, replaces the
// samplers: one per agent, so that the next profiler's start finds as many as agents.
TEST(Rocp, ARegistrationAfterTheFirstKeepsOneSamplerPerAgent) {
  in_child(2, {}, [] {
    {
      RdcRocpBase first;
      ASSERT_EQ(bulk(first, 1, RDC_FI_PROF_ELAPSED_CYCLES).field_status, RDC_ST_OK);
    }
    rdc_fake_rocp::register_again();
    EXPECT_EQ(amd::rdc::CounterSampler::get_samplers().size(), 2u);
    RdcRocpBase second;
    const Read r = bulk(second, 1, RDC_FI_PROF_ELAPSED_CYCLES);
    EXPECT_EQ(r.field_status, RDC_ST_OK);
    EXPECT_EQ(r.value, rdc_fake_rocp::value_of(1, "GRBM_COUNT"));
  });
}

// A sampler that a failed tool_init() made registered its context with itself as the user_data,
// which rocprofiler-sdk keeps: the sampler must stay alive. Starting that context calls the
// sampler; a build with AddressSanitizer reports a use after free if it was destroyed. Without
// AddressSanitizer this test passes either way.
TEST(Rocp, ASamplerThatAFailedToolInitDropsStaysAlive) {
  rdc_fake_rocp::Config config;
  config.agents = 2;
  config.failures = {{Call::CreateContext, -1, 2, 1}};  // the second sampler's context
  in_child(2, config, [] {
    RdcRocpBase rocp;
    EXPECT_EQ(bulk(rocp, 0, RDC_FI_PROF_ELAPSED_CYCLES).status, RDC_ST_FAIL_LOAD_MODULE);
    EXPECT_TRUE(amd::rdc::CounterSampler::get_samplers().empty());
    rdc_fake_rocp::start_registered_contexts();
  });
}

// The module side.

rdc_gpu_field_t kElapsed[] = {{0, RDC_FI_PROF_ELAPSED_CYCLES}};

rdc_status_t collect(rdc_gpu_field_value_t* values, uint32_t count, void* user_data) {
  auto* out = static_cast<std::vector<rdc_gpu_field_value_t>*>(user_data);
  out->insert(out->end(), values, values + count);
  return RDC_ST_OK;
}

// The values that the module's read of `fields` hands its callback.
std::vector<rdc_gpu_field_value_t> read(std::vector<rdc_gpu_field_t> fields,
                                        rdc_status_t expected = RDC_ST_OK) {
  std::vector<rdc_gpu_field_value_t> got;
  EXPECT_EQ(rdc_telemetry_fields_value_get(fields.data(), static_cast<uint32_t>(fields.size()),
                                           collect, &got),
            expected);
  return got;
}

// The status the module's read of GPU 0's elapsed cycles gives the field.
rdc_status_t read_status() {
  const auto got = read({kElapsed[0]});
  return got.size() == 1 ? static_cast<rdc_status_t>(got[0].field_value.status)
                         : RDC_ST_UNKNOWN_ERROR;
}

void watch() { EXPECT_EQ(rdc_telemetry_fields_watch(kElapsed, 1), RDC_ST_OK); }
void unwatch() { EXPECT_EQ(rdc_telemetry_fields_unwatch(kElapsed, 1), RDC_ST_OK); }

// The process id of the module's running helper, or -1.
pid_t helper() { return rocp_p != nullptr ? rocp_p->helper_pid() : -1; }

// Whether the process `pid` is gone, exited and reaped, within `wait`. No helper (-1) is not.
bool gone(pid_t pid, milliseconds wait = scaled(10000)) {
  if (pid <= 0) return false;
  const Clock::time_point deadline = Clock::now() + wait;
  while (kill(pid, 0) == 0 || errno != ESRCH) {
    if (Clock::now() >= deadline) return false;
    std::this_thread::sleep_for(milliseconds(10));
  }
  return true;
}

// Stops the helper with SIGSTOP and waits until all its threads have: until then, its thread that
// watches the socket could still see the module's end close, and end it.
void stop_helper(pid_t pid) {
  ASSERT_EQ(kill(pid, SIGSTOP), 0) << strerror(errno);
  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, WUNTRACED), pid) << strerror(errno);
  ASSERT_TRUE(WIFSTOPPED(status)) << "wait status " << status;
}

// The numbers on x86-64, aarch64 and ppc64, for headers older than close_range() (5.9) or clone3().
#ifndef __NR_close_range
#define __NR_close_range 436
#endif
#ifndef __NR_clone3
#define __NR_clone3 435
#endif

// What filter_calls() makes fail, as an older or smaller system would: close_range() with ENOSYS,
// as before Linux 5.9; opening a directory with EACCES, and reading one with EIO, as without a
// whole /proc; a new thread with EAGAIN, as at a thread limit (clone3() answers ENOSYS, so that
// glibc uses clone()).
enum : uint32_t {
  kNoCloseRange = 1,
  kNoDirectories = 2,
  kNoDirectoryReads = 4,
  kNoThreads = 8,
};

// Makes this thread, and the programs that it starts, fail the calls that `what` names. False when
// the thread cannot filter its system calls.
bool filter_calls(uint32_t what) {
  constexpr uint32_t kNr = offsetof(seccomp_data, nr);
  // The low 32 bits of argument n.
  const auto arg = [](uint32_t n) {
    return static_cast<uint32_t>(offsetof(seccomp_data, args) + n * sizeof(uint64_t) +
                                 (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__ ? 4 : 0));
  };
  std::vector<sock_filter> filter = {BPF_STMT(BPF_LD | BPF_W | BPF_ABS, kNr)};
  const auto fail = [&filter](uint32_t nr, uint32_t error) {
    filter.insert(filter.end(), {BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, nr, 0, 1),
                                 BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | error)});
  };
  // When argument n has a bit of `mask`; the call's number is loaded again after the test.
  const auto fail_if = [&filter, &arg](uint32_t nr, uint32_t n, uint32_t mask, uint32_t error) {
    filter.insert(filter.end(), {BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, nr, 0, 4),
                                 BPF_STMT(BPF_LD | BPF_W | BPF_ABS, arg(n)),
                                 BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K, mask, 0, 1),
                                 BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | error),
                                 BPF_STMT(BPF_LD | BPF_W | BPF_ABS, kNr)});
  };
  if ((what & kNoCloseRange) != 0) fail(__NR_close_range, ENOSYS);
  if ((what & kNoDirectories) != 0) fail_if(__NR_openat, 2, O_DIRECTORY, EACCES);
  if ((what & kNoDirectoryReads) != 0) fail(__NR_getdents64, EIO);
  if ((what & kNoThreads) != 0) {
    fail(__NR_clone3, ENOSYS);
    fail_if(__NR_clone, 0, CLONE_THREAD, EAGAIN);
  }
  filter.push_back(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW));
  const sock_fprog program = {static_cast<unsigned short>(filter.size()), filter.data()};
  return prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0 &&
         prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program) == 0;
}

// Whether a process here can filter its system calls: a container's own filter may forbid it.
bool can_filter_calls() {
  fflush(nullptr);
  const pid_t pid = fork();
  if (pid == 0) {
    _exit(filter_calls(kNoCloseRange | kNoDirectories | kNoDirectoryReads | kNoThreads) ? 0 : 1);
  }
  int status = 0;
  return pid > 0 && waitpid(pid, &status, 0) == pid && WIFEXITED(status) &&
         WEXITSTATUS(status) == 0;
}

// The first watch starts the helper, which the reads of every GPU use, and the last unwatch stops
// it: the helper exits, and with it the process that held the GPUs' compute driver.
TEST(RocpHelper, AWatchStartsTheHelperAndTheLastUnwatchStopsIt) {
  in_child(2, {}, [] {
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    EXPECT_EQ(helper(), -1);
    watch();
    const pid_t pid = helper();
    ASSERT_GT(pid, 0);
    const auto got = read({{0, RDC_FI_PROF_ELAPSED_CYCLES}, {1, RDC_FI_PROF_ELAPSED_CYCLES}});
    ASSERT_EQ(got.size(), 2u);
    for (uint32_t gpu = 0; gpu < 2; ++gpu) {
      EXPECT_EQ(got[gpu].gpu_index, gpu);
      EXPECT_EQ(got[gpu].field_value.field_id, RDC_FI_PROF_ELAPSED_CYCLES);
      EXPECT_EQ(got[gpu].field_value.status, RDC_ST_OK);
      EXPECT_EQ(got[gpu].field_value.type, DOUBLE);
      EXPECT_EQ(got[gpu].field_value.value.dbl, rdc_fake_rocp::value_of(gpu, "GRBM_COUNT"));
    }
    EXPECT_EQ(helper(), pid);
    // Its profiler started the runtime once: what the helpers that start none must not log.
    EXPECT_EQ(logged("hsa_init"), std::vector<std::string>{std::to_string(pid)});
    unwatch();
    EXPECT_EQ(helper(), -1);
    EXPECT_TRUE(gone(pid));
    EXPECT_EQ(logged("start").size(), 1u);
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
  });
}

// The process that loads the module (rdcd, or a program that embeds RDC) never starts the
// profiler itself: hsa_init() opens the GPUs' compute driver, which the process would then hold
// until it exits, and with it the GPU partition modes. Here the fake profiler of this process
// counts the calls; the values come from the helper's.
TEST(RocpHelper, TheModulesProcessNeverStartsTheProfiler) {
  in_child(1, {}, [] {
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    watch();
    const auto got = read({kElapsed[0]});
    ASSERT_EQ(got.size(), 1u);
    EXPECT_EQ(got[0].field_value.status, RDC_ST_OK);
    EXPECT_EQ(got[0].field_value.value.dbl, rdc_fake_rocp::value_of(0, "GRBM_COUNT"));
    unwatch();
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
    EXPECT_EQ(rdc_fake_rocp::calls(Call::HsaInit), 0u);
  });
}

// A read when nothing is watched, as one that began before the last unwatch, reads nothing and
// starts no helper: else a helper would hold the GPUs again after the last unwatch.
TEST(RocpHelper, AReadWhenNothingIsWatchedStartsNoHelper) {
  in_child(1, {}, [] {
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    EXPECT_TRUE(read({kElapsed[0]}).empty());
    EXPECT_EQ(helper(), -1);
    watch();
    const pid_t pid = helper();
    unwatch();
    EXPECT_TRUE(read({kElapsed[0]}).empty());
    EXPECT_EQ(helper(), -1);
    EXPECT_TRUE(gone(pid));
    EXPECT_EQ(logged("start").size(), 1u);
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
  });
}

// A helper that dies during a read fails it, and the reads after it fail at once with no new
// helper until a delay has passed: a profiler that cannot work is not started again at every
// read. A new watch after the last unwatch starts afresh.
TEST(RocpHelper, AHelperThatDiesFailsTheReadAndIsNotStartedAgainAtOnce) {
  in_child(1, {},
           [] {
             ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
             watch();
             const pid_t first = helper();
             ASSERT_GT(first, 0);
             EXPECT_EQ(read_status(), RDC_ST_UNKNOWN_ERROR);
             EXPECT_EQ(helper(), -1);
             EXPECT_TRUE(gone(first));
             EXPECT_EQ(read_status(), RDC_ST_UNKNOWN_ERROR);
             EXPECT_EQ(helper(), -1);
             EXPECT_EQ(logged("start").size(), 1u);
             unwatch();
             watch();
             const pid_t second = helper();
             EXPECT_GT(second, 0);
             EXPECT_NE(second, first);
             EXPECT_EQ(read_status(), RDC_ST_UNKNOWN_ERROR);  // it dies at its first sample too
             EXPECT_TRUE(gone(second));
             EXPECT_EQ(logged("start").size(), 2u);
             unwatch();
             EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
           },
           {{"RDC_FAKE_ROCP_SAMPLE", "kill:1"}});
}

// A helper that does not answer a read in time fails it, and is killed when it does not exit.
TEST(RocpHelper, AHelperThatDoesNotAnswerIsKilled) {
  in_child(1, {},
           [] {
             // Longer than the stop below takes: a read that timed out first would stop the
             // helper, and its socket-watch thread would end it.
             g_timeouts.reply = scaled(2000);
             g_timeouts.exit = milliseconds(1000);
             ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
             watch();
             const pid_t pid = helper();
             ASSERT_GT(pid, 0);
             const Clock::time_point start = Clock::now();
             rdc_status_t status = RDC_ST_OK;
             std::thread reader([&] { status = read_status(); });
             // It hangs in its first sample, which it logs first; stopped there, it cannot end
             // when the module closes its socket either.
             const Clock::time_point deadline = Clock::now() + scaled(10000);
             while (logged("sample").empty() && Clock::now() < deadline) {
               std::this_thread::sleep_for(milliseconds(10));
             }
             EXPECT_EQ(logged("sample").size(), 1u);
             EXPECT_NO_FATAL_FAILURE(stop_helper(pid));  // the reader must still be joined
             reader.join();
             EXPECT_EQ(status, RDC_ST_UNKNOWN_ERROR);
             EXPECT_GE(Clock::now() - start, scaled(2000));  // the reply timeout ended it
             EXPECT_LT(Clock::now() - start, scaled(15000));
             EXPECT_EQ(helper(), -1);
             EXPECT_TRUE(gone(pid));
             unwatch();
             EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
           },
           {{"RDC_FAKE_ROCP_SAMPLE", "hang:1"}});
}

// A helper whose profiler cannot start says so and exits; the reads fail with its status until
// the delay has passed, and the first read after it starts a new helper: the GPUs or their
// driver may not have been ready.
TEST(RocpHelper, AHelperWhoseProfilerCannotStartIsStartedAgainAfterTheDelay) {
  in_child(1, {},
           [] {
             g_timeouts.retry = scaled(1000);
             ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
             watch();
             const pid_t pid = helper();
             ASSERT_GT(pid, 0);
             EXPECT_EQ(read_status(), RDC_ST_FAIL_LOAD_MODULE);
             EXPECT_TRUE(gone(pid));
             EXPECT_EQ(read_status(), RDC_ST_FAIL_LOAD_MODULE);  // within the delay: no helper
             EXPECT_EQ(logged("start").size(), 1u);
             std::this_thread::sleep_for(scaled(1500));
             EXPECT_EQ(read_status(), RDC_ST_FAIL_LOAD_MODULE);
             EXPECT_EQ(logged("start").size(), 2u);
             EXPECT_TRUE(logged("sample").empty());
             unwatch();
             EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
           },
           {{"RDC_FAKE_ROCP_FAIL_HSA_INIT", "1"}});
}

// After a helper died, the first read past the delay starts a new one, which reads.
TEST(RocpHelper, AHelperIsStartedAgainAfterTheDelay) {
  in_child(1, {},
           [] {
             g_timeouts.retry = scaled(1000);
             ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
             watch();
             EXPECT_EQ(read_status(), RDC_ST_UNKNOWN_ERROR);  // it dies at its first sample
             EXPECT_EQ(read_status(), RDC_ST_UNKNOWN_ERROR);  // within the delay: no helper
             EXPECT_EQ(logged("start").size(), 1u);
             std::this_thread::sleep_for(scaled(1500));
             EXPECT_EQ(read_status(), RDC_ST_OK);
             EXPECT_EQ(logged("start").size(), 2u);
             unwatch();
             EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
           },
           {{"RDC_FAKE_ROCP_SAMPLE", "kill-first:1"}});
}

// The delay doubles with each failure in a row, up to its longest.
TEST(RocpHelper, TheDelayDoublesUpToItsLongest) {
  in_child(1, {},
           [] {
             g_timeouts.retry = scaled(600);
             g_timeouts.retry_max = scaled(1200);
             ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
             watch();
             EXPECT_EQ(read_status(), RDC_ST_UNKNOWN_ERROR);  // helper 1 dies: 0.6 s
             std::this_thread::sleep_for(scaled(900));
             EXPECT_EQ(read_status(), RDC_ST_UNKNOWN_ERROR);  // helper 2 dies: 1.2 s
             EXPECT_EQ(logged("start").size(), 2u);
             std::this_thread::sleep_for(scaled(600));
             EXPECT_EQ(read_status(), RDC_ST_UNKNOWN_ERROR);  // within the 1.2 s
             EXPECT_EQ(logged("start").size(), 2u);
             std::this_thread::sleep_for(scaled(900));
             EXPECT_EQ(read_status(), RDC_ST_UNKNOWN_ERROR);  // helper 3 dies: 2.4 s, cut to 1.2
             EXPECT_EQ(logged("start").size(), 3u);
             std::this_thread::sleep_for(scaled(1800));
             EXPECT_EQ(read_status(), RDC_ST_UNKNOWN_ERROR);  // helper 4
             EXPECT_EQ(logged("start").size(), 4u);
             unwatch();
             EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
           },
           {{"RDC_FAKE_ROCP_SAMPLE", "kill:1"}});
}

// The last unwatch while a read waits on the helper ends the read at once. A watch that comes
// before that read has ended starts a helper of its own, which the ended read leaves running.
TEST(RocpHelper, TheLastUnwatchEndsAReadInFlight) {
  in_child(1, {},
           [] {
             g_timeouts.exit = milliseconds(1000);  // a helper that does not end is killed after it
             ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
             watch();
             const pid_t first = helper();
             ASSERT_GT(first, 0);
             rdc_status_t status = RDC_ST_OK;
             Clock::time_point ended;
             std::thread reader([&] {
               status = read_status();
               ended = Clock::now();
             });
             // The helper hangs in its first sample, which it logs first.
             const Clock::time_point deadline = Clock::now() + scaled(10000);
             while (logged("sample").empty() && Clock::now() < deadline) {
               std::this_thread::sleep_for(milliseconds(10));
             }
             EXPECT_EQ(logged("sample").size(), 1u);
             const Clock::time_point unwatched = Clock::now();
             unwatch();
             watch();
             const pid_t second = helper();
             reader.join();
             EXPECT_EQ(status, RDC_ST_UNKNOWN_ERROR);
             EXPECT_LT(ended - unwatched, scaled(5000));
             EXPECT_GT(second, 0);
             EXPECT_NE(second, first);
             EXPECT_EQ(helper(), second);
             EXPECT_TRUE(gone(first));
             unwatch();
             EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
           },
           {{"RDC_FAKE_ROCP_SAMPLE", "hang:1"}});
}

// The delay starts again from Timeouts::retry after a good read, and after the last unwatch: else
// a helper that dies once in a while, or a new watch, would wait out the doubled delays of
// failures long past. Each helper here reads once and dies at its second sample, until the
// case makes the next ones die at their first.
TEST(RocpHelper, TheDelayStartsAgainAfterAGoodReadAndAfterTheLastUnwatch) {
  in_child(1, {},
           [] {
             const milliseconds retry = scaled(400);
             g_timeouts.retry = retry;
             g_timeouts.retry_max = retry * 8;
             const milliseconds past_one_delay = retry + retry / 2;  // within two
             ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
             watch();
             EXPECT_EQ(read_status(), RDC_ST_OK);             // helper 1
             EXPECT_EQ(read_status(), RDC_ST_UNKNOWN_ERROR);  // it dies: one delay
             std::this_thread::sleep_for(past_one_delay);
             EXPECT_EQ(read_status(), RDC_ST_OK);             // helper 2
             EXPECT_EQ(read_status(), RDC_ST_UNKNOWN_ERROR);  // it dies: one delay, not two
             std::this_thread::sleep_for(past_one_delay);
             EXPECT_EQ(read_status(), RDC_ST_OK);  // helper 3
             EXPECT_EQ(logged("start").size(), 3u);
             setenv("RDC_FAKE_ROCP_SAMPLE", "kill:1", 1);
             EXPECT_EQ(read_status(), RDC_ST_UNKNOWN_ERROR);  // helper 3 dies: one delay
             std::this_thread::sleep_for(past_one_delay);
             EXPECT_EQ(read_status(), RDC_ST_UNKNOWN_ERROR);  // helper 4 dies: two delays
             unwatch();
             watch();                                         // helper 5
             EXPECT_EQ(read_status(), RDC_ST_UNKNOWN_ERROR);  // it dies: one delay, not four
             std::this_thread::sleep_for(past_one_delay);
             EXPECT_EQ(read_status(), RDC_ST_UNKNOWN_ERROR);  // helper 6
             EXPECT_EQ(logged("start").size(), 6u);
             unwatch();
             EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
           },
           {{"RDC_FAKE_ROCP_SAMPLE", "kill:2"}});
}

// The last destroy while a read waits on the helper ends the read at once, and waits for the
// helper: one that does not exit (it hangs in its sample, stopped there by SIGSTOP so that the end
// of its socket cannot end it) is killed after Timeouts::exit, and is gone when the destroy
// returns.
TEST(RocpHelper, TheLastDestroyEndsAReadInFlightAndWaitsForItsHelper) {
  in_child(1, {},
           [] {
             g_timeouts.exit = milliseconds(500);
             ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
             watch();
             const pid_t pid = helper();
             ASSERT_GT(pid, 0);
             rdc_status_t status = RDC_ST_OK;
             std::thread reader([&] { status = read_status(); });
             const Clock::time_point deadline = Clock::now() + scaled(10000);
             while (logged("sample").empty() && Clock::now() < deadline) {
               std::this_thread::sleep_for(milliseconds(10));
             }
             EXPECT_EQ(logged("sample").size(), 1u);
             EXPECT_NO_FATAL_FAILURE(stop_helper(pid));  // the reader must still be joined
             const Clock::time_point start = Clock::now();
             EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
             EXPECT_GE(Clock::now() - start, milliseconds(500));
             EXPECT_TRUE(gone(pid, milliseconds(0)));
             reader.join();
             EXPECT_EQ(status, RDC_ST_UNKNOWN_ERROR);
           },
           {{"RDC_FAKE_ROCP_SAMPLE", "hang:1"}});
}

// The last destroy waits for the helper that the last unwatch stopped, which a thread of its own
// reaps: one that does not exit (stopped by SIGSTOP here) is killed after Timeouts::exit, and is
// gone when the destroy returns. The unwatch, which the watch table calls under its lock, does
// not wait for it.
TEST(RocpHelper, TheLastDestroyWaitsForTheHelperThatTheLastUnwatchStopped) {
  in_child(1, {}, [] {
    g_timeouts.exit = scaled(1000);
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    watch();
    ASSERT_EQ(read_status(), RDC_ST_OK);
    const pid_t pid = helper();
    ASSERT_GT(pid, 0);
    ASSERT_NO_FATAL_FAILURE(stop_helper(pid));
    const Clock::time_point start = Clock::now();
    unwatch();
    EXPECT_LT(Clock::now() - start, scaled(500));
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
    EXPECT_GE(Clock::now() - start, scaled(1000));
    EXPECT_TRUE(gone(pid, milliseconds(0)));
  });
}

// A watch that got the module's client before the last destroy and calls it after starts no
// helper, and reads after it, as one that the watch table began before it, read nothing: also
// when the destroy came while a handle still watched.
TEST(RocpHelper, AWatchAfterTheLastDestroyStartsNothing) {
  in_child(1, {}, [] {
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    const std::shared_ptr<amd::rdc::RdcRocpHelperClient> client = rocp_p;
    ASSERT_NE(client, nullptr);
    watch();
    ASSERT_EQ(read_status(), RDC_ST_OK);
    const pid_t pid = helper();
    ASSERT_GT(pid, 0);
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
    EXPECT_TRUE(gone(pid, milliseconds(0)));
    client->add_watcher();
    EXPECT_EQ(client->helper_pid(), -1);
    std::vector<rdc_field_value_data> values;
    std::vector<rdc_field_type_t> types;
    std::vector<rdc_status_t> statuses;
    EXPECT_FALSE(client->read(0, {kElapsed[0].field_id}, &values, &types, &statuses));
    EXPECT_EQ(client->helper_pid(), -1);
  });
}

// One capability set from a status file of /proc: "CapEff", "CapPrm", "CapInh" or "CapBnd".
uint64_t capabilities(const std::filesystem::path& status_file, const std::string& set) {
  std::ifstream status(status_file);
  for (std::string line; std::getline(status, line);) {
    if (line.compare(0, set.size() + 1, set + ":") == 0) {
      return std::stoull(line.substr(set.size() + 1), nullptr, 16);
    }
  }
  return ~uint64_t{0};
}

// A root rdcd keeps CAP_DAC_OVERRIDE out of its effective set, but the helper would get it back at
// its exec: the helper drops it from every set of its first thread, before its profiler starts
// the others. Only root tests can tell; this one also puts the capability in its inheritable set,
// which the helper would keep through its exec, and has the fake runtime start a thread.
TEST(RocpHelper, TheHelperRunsWithoutDacOverride) {
  const uint64_t dac_override = uint64_t{1} << CAP_DAC_OVERRIDE;
  if (geteuid() != 0 || (capabilities("/proc/self/status", "CapBnd") & dac_override) == 0 ||
      (capabilities("/proc/self/status", "CapPrm") & dac_override) == 0) {
    GTEST_SKIP() << "needs root, with CAP_DAC_OVERRIDE in its bounding and permitted sets";
  }
  in_child(1, {}, [dac_override] {
    // The helper inherits it: its fake runtime then starts a thread in hsa_init().
    setenv("RDC_FAKE_ROCP_INIT_THREAD", "1", 1);
    __user_cap_header_struct header = {_LINUX_CAPABILITY_VERSION_3, 0};
    __user_cap_data_struct data[_LINUX_CAPABILITY_U32S_3] = {};
    ASSERT_EQ(syscall(SYS_capget, &header, data), 0) << strerror(errno);
    data[CAP_TO_INDEX(CAP_DAC_OVERRIDE)].inheritable |= CAP_TO_MASK(CAP_DAC_OVERRIDE);
    ASSERT_EQ(syscall(SYS_capset, &header, data), 0) << strerror(errno);
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    watch();
    ASSERT_EQ(read_status(), RDC_ST_OK);
    const pid_t pid = helper();
    ASSERT_GT(pid, 0);
    int threads = 0;
    for (const auto& task :
         std::filesystem::directory_iterator("/proc/" + std::to_string(pid) + "/task")) {
      ++threads;
      for (const char* set : {"CapEff", "CapPrm", "CapInh"}) {
        EXPECT_EQ(capabilities(task.path() / "status", set) & dac_override, 0u)
            << task.path() << " " << set;
      }
    }
    // Its main thread, its watch of the socket and the thread that the fake runtime started.
    EXPECT_GE(threads, 3);
    unwatch();
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
  });
}

// A helper whose module's program ends without stopping it, as when rdcd is killed, ends too, also
// when its profiler hangs in a call that never returns (its first sample here). The program that
// ran the module is a child of this one, which, a subreaper, gets the helper when it is killed.
TEST(RocpHelper, AHelperEndsWhenTheProgramThatStartedItIsKilled) {
  in_child(1, {},
           [] {
             ASSERT_EQ(prctl(PR_SET_CHILD_SUBREAPER, 1), 0) << strerror(errno);
             int fds[2];
             ASSERT_EQ(pipe2(fds, O_CLOEXEC), 0) << strerror(errno);
             fflush(nullptr);
             const pid_t program = fork();
             ASSERT_NE(program, -1) << strerror(errno);
             if (program == 0) {
               // No gtest assertion here: this process's results are not the test's.
               pid_t pid = -1;
               rdc_gpu_field_t field[] = {kElapsed[0]};
               if (rdc_module_init(0) == RDC_ST_OK &&
                   rdc_telemetry_fields_watch(field, 1) == RDC_ST_OK) {
                 pid = helper();
                 std::thread([] {
                   rdc_gpu_field_t read_field[] = {kElapsed[0]};
                   std::vector<rdc_gpu_field_value_t> got;
                   rdc_telemetry_fields_value_get(read_field, 1, collect, &got);
                 }).detach();
                 const Clock::time_point deadline = Clock::now() + scaled(10000);
                 while (logged("sample").empty() && Clock::now() < deadline) {
                   std::this_thread::sleep_for(milliseconds(10));
                 }
                 if (logged("sample").empty()) pid = -1;
               }
               if (::write(fds[1], &pid, sizeof(pid)) != sizeof(pid)) _exit(1);
               raise(SIGKILL);
             }
             close(fds[1]);
             pid_t pid = -1;
             EXPECT_EQ(::read(fds[0], &pid, sizeof(pid)), static_cast<ssize_t>(sizeof(pid)));
             close(fds[0]);
             int status = 0;
             ASSERT_EQ(waitpid(program, &status, 0), program) << strerror(errno);
             EXPECT_TRUE(WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL) << status;
             ASSERT_GT(pid, 0) << "the program did not get its helper to hang in a sample";
             pid_t reaped = 0;
             const Clock::time_point deadline = Clock::now() + scaled(5000);
             while ((reaped = waitpid(pid, &status, WNOHANG)) == 0 && Clock::now() < deadline) {
               std::this_thread::sleep_for(milliseconds(10));
             }
             EXPECT_EQ(reaped, pid) << "the helper " << pid << " still runs";
             if (reaped == pid) {
               EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << status;
             } else {
               kill(pid, SIGKILL);
               waitpid(pid, nullptr, 0);
             }
           },
           {{"RDC_FAKE_ROCP_SAMPLE", "hang:1"}});
}

// A process that ignores SIGCHLD has its children reaped for it: the module's wait for its
// helper ends when the helper is gone, without a kill of what may then be another process.
TEST(RocpHelper, AProcessThatIgnoresSigchldStopsItsHelper) {
  in_child(1, {}, [] {
    signal(SIGCHLD, SIG_IGN);
    // Beyond the bound below: a wait that ran into the kill would show.
    g_timeouts.exit = scaled(5000);
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    watch();
    ASSERT_EQ(read_status(), RDC_ST_OK);
    const pid_t pid = helper();
    ASSERT_GT(pid, 0);
    const Clock::time_point start = Clock::now();
    unwatch();
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
    EXPECT_LT(Clock::now() - start, scaled(3000));
    EXPECT_TRUE(gone(pid));
  });
}

// A child that the process forks without exec, as a worker of an embedding program, leaves the
// helper alone: the helper and its socket are its parent's. In the child, the client reads
// nothing and stops nothing, also when the child's exit destroys it.
TEST(RocpHelper, AForkedChildThatExitsLeavesTheHelperAlone) {
  in_child(1, {}, [] {
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    watch();
    ASSERT_EQ(read_status(), RDC_ST_OK);
    const pid_t pid = helper();
    ASSERT_GT(pid, 0);
    fflush(nullptr);
    const pid_t child = fork();
    ASSERT_NE(child, -1);
    if (child == 0) {
      rdc_telemetry_fields_unwatch(kElapsed, 1);
      std::vector<rdc_gpu_field_value_t> got;
      rdc_telemetry_fields_value_get(kElapsed, 1, collect, &got);
      rocp_p.reset();  // as the child's exit() destroys the module's client
      _exit(got.empty() ? 0 : 3);
    }
    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << status;
    EXPECT_EQ(read_status(), RDC_ST_OK);
    EXPECT_EQ(helper(), pid);
    unwatch();
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
  });
}

// A child forked without exec before any watch starts no helper when it watches: the client is its
// parent's, which starts its own helper as before.
TEST(RocpHelper, AForkedChildThatWatchesStartsNoHelper) {
  in_child(1, {}, [] {
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    fflush(nullptr);
    const pid_t child = fork();
    ASSERT_NE(child, -1);
    if (child == 0) {
      rdc_telemetry_fields_watch(kElapsed, 1);
      _exit(helper() == -1 ? 0 : 3);
    }
    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << status;
    EXPECT_EQ(helper(), -1);
    watch();
    EXPECT_GT(helper(), 0);
    EXPECT_EQ(read_status(), RDC_ST_OK);
    unwatch();
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
  });
}

// An unwatch when nothing is watched changes nothing: the next watch's unwatch stops its helper.
TEST(RocpHelper, AnUnwatchWithoutAWatchChangesNothing) {
  in_child(1, {}, [] {
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    unwatch();
    watch();
    const pid_t pid = helper();
    ASSERT_GT(pid, 0);
    unwatch();
    EXPECT_EQ(helper(), -1);
    EXPECT_TRUE(gone(pid));
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
  });
}

// The module reports every profiler field, before a helper has started and after.
TEST(RocpHelper, TheModuleReportsEveryProfilerField) {
  in_child(1, {}, [] {
    const auto query = [] {
      std::vector<uint32_t> ids(MAX_NUM_FIELDS);
      uint32_t count = 0;
      EXPECT_EQ(rdc_telemetry_fields_query(ids.data(), &count), RDC_ST_OK);
      ids.resize(count);
      return std::set<uint32_t>(ids.begin(), ids.end());
    };
    std::set<uint32_t> all;
    for (const auto& [field, metric] : amd::rdc::rocp_field_metrics()) all.insert(field);
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    EXPECT_EQ(query(), all);
    watch();
    EXPECT_EQ(read_status(), RDC_ST_OK);
    EXPECT_EQ(query(), all);
    unwatch();
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
  });
}

// A read of as many fields as a message holds works; one of more fails, and the helper serves the
// next read.
TEST(RocpHelper, AReadOfMoreFieldsThanAMessageHoldsFails) {
  in_child(1, {}, [] {
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    watch();
    const std::vector<rdc_gpu_field_t> most(ipc::kMaxFields, kElapsed[0]);
    const auto read_most = read(most);
    ASSERT_EQ(read_most.size(), most.size());
    for (const auto& value : read_most) EXPECT_EQ(value.field_value.status, RDC_ST_OK);
    const std::vector<rdc_gpu_field_t> fields(ipc::kMaxFields + 1, kElapsed[0]);
    const auto got = read(fields);
    ASSERT_EQ(got.size(), fields.size());
    for (const auto& value : got) EXPECT_EQ(value.field_value.status, RDC_ST_MAX_LIMIT);
    EXPECT_EQ(read_status(), RDC_ST_OK);
    unwatch();
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
  });
}

// The telemetry may name a GPU by its partition instance index (gS.P), which reads that GPU's
// agent.
TEST(RocpHelper, APartitionInstanceIndexReadsItsGpu) {
  in_child(2, {}, [] {
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    watch();
    const auto table = amd::rdc::get_flat_gpu_table();
    ASSERT_EQ(table->size(), 2u);
    rdc_entity_info_t info{};
    info.device_index = (*table)[1].socket_index;
    info.instance_index = (*table)[1].proc_index;
    info.entity_role = RDC_DEVICE_ROLE_PARTITION_INSTANCE;
    const auto got = read({{rdc_get_entity_index_from_info(info), RDC_FI_PROF_ELAPSED_CYCLES}});
    ASSERT_EQ(got.size(), 1u);
    EXPECT_EQ(got[0].field_value.status, RDC_ST_OK);
    EXPECT_EQ(got[0].field_value.value.dbl, rdc_fake_rocp::value_of(1, "GRBM_COUNT"));
    unwatch();
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
  });
}

// Without ROCPROFILER_METRICS_PATH, a helper installed as <prefix>/libexec/rdc/rdc_rocp_helper
// takes rocprofiler-sdk's metrics from <prefix>/share/rocprofiler-sdk, and does not start its
// profiler when they are not there.
TEST(RocpHelper, TheHelperFindsTheMetricsOfItsInstallation) {
  in_child(1, {}, [] {
    const std::filesystem::path prefix = std::filesystem::path(g_log).parent_path() / "prefix";
    std::filesystem::create_directories(prefix / "libexec/rdc");
    std::filesystem::copy_file(g_helper, prefix / "libexec/rdc/rdc_rocp_helper");
    g_helper = (prefix / "libexec/rdc/rdc_rocp_helper").string();
    unsetenv("ROCPROFILER_METRICS_PATH");
    // The copy finds librdc_bootstrap where this program does.
    Dl_info info = {};
    ASSERT_NE(dladdr(reinterpret_cast<void*>(&rdc_status_string), &info), 0);
    std::string libraries = std::filesystem::path(info.dli_fname).parent_path().string();
    if (const char* more = getenv("LD_LIBRARY_PATH")) libraries += std::string(":") + more;
    setenv("LD_LIBRARY_PATH", libraries.c_str(), 1);
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    watch();
    EXPECT_EQ(read_status(), RDC_ST_FAIL_LOAD_MODULE);
    unwatch();
    std::filesystem::create_directories(prefix / "share/rocprofiler-sdk");
    watch();
    EXPECT_EQ(read_status(), RDC_ST_OK);
    const auto samples = logged("sample");
    ASSERT_EQ(samples.size(), 1u);
    const std::string metrics = (prefix / "share/rocprofiler-sdk").string();
    EXPECT_NE(samples[0].find(" ROCPROFILER_METRICS_PATH=" + metrics + " "), std::string::npos)
        << samples[0];
    unwatch();
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
  });
}

// A module whose helper is not installed does not load; one whose helper cannot be started fails
// the reads.
TEST(RocpHelper, AModuleWithoutItsHelperDoesNotWork) {
  in_child(1, {}, [] {
    g_helper = "";
    EXPECT_EQ(rdc_module_init(0), RDC_ST_FAIL_LOAD_MODULE);
    g_helper = "/nonexistent/rdc_rocp_helper";
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    watch();
    EXPECT_EQ(helper(), -1);
    EXPECT_EQ(read_status(), RDC_ST_FAIL_LOAD_MODULE);
    unwatch();
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
  });
}

// A helper that cannot open the GPUs' compute driver says so before its profiler starts, whose
// start would end the helper: the reads fail. Its permissions, a device cgroup or a security
// module can refuse the driver; here the device is a directory, which open() refuses whoever runs
// the tests.
TEST(RocpHelper, AHelperThatCannotOpenTheComputeDriverFailsTheReads) {
  in_child(1, {}, [] {
    g_device = std::filesystem::path(g_log).parent_path().string();
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    // The helper logs to its standard output, the module's: a file while it starts.
    const std::string out = g_device + "/helper.out";
    fflush(nullptr);
    const int saved = fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, 3);
    const int file = open(out.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    ASSERT_GE(saved, 0) << strerror(errno);
    ASSERT_GE(file, 0) << strerror(errno);
    ASSERT_EQ(dup2(file, STDOUT_FILENO), STDOUT_FILENO);
    close(file);
    watch();
    const pid_t pid = helper();
    const rdc_status_t status = read_status();
    fflush(nullptr);
    ASSERT_EQ(dup2(saved, STDOUT_FILENO), STDOUT_FILENO);
    close(saved);
    std::ifstream log(out);
    std::string text;
    for (std::string line; std::getline(log, line);) text += line + "\n";
    // A failure while stdout went to the file printed there; a later one shows the file too.
    if (::testing::Test::HasFailure()) {
      ADD_FAILURE() << "the output while the helper started:\n" << text;
    }
    SCOPED_TRACE("the output while the helper started:\n" + text);
    ASSERT_GT(pid, 0);
    EXPECT_EQ(status, RDC_ST_FAIL_LOAD_MODULE);
    EXPECT_TRUE(gone(pid));
    EXPECT_NE(text.find("The profiler helper cannot open " + g_device + ": Is a directory"),
              std::string::npos);
    EXPECT_EQ(logged("start").size(), 1u);
    EXPECT_TRUE(logged("sample").empty());
    unwatch();
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
  });
}

// The module's read passes every field to the callback, a GPU's whose read failed with its
// status, so that the watch table records the attempt. GPU 1 has no profiler agent here.
TEST(RocpHelper, AGpuWithoutAProfilerAgentReachesTheCallback) {
  in_child(2, {},
           [] {
             ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
             watch();
             const auto got =
                 read({{0, RDC_FI_PROF_ELAPSED_CYCLES}, {1, RDC_FI_PROF_ELAPSED_CYCLES}});
             ASSERT_EQ(got.size(), 2u);
             EXPECT_EQ(got[0].gpu_index, 0u);
             EXPECT_EQ(got[0].field_value.status, RDC_ST_OK);
             EXPECT_EQ(got[1].gpu_index, 1u);
             EXPECT_EQ(got[1].field_value.field_id, RDC_FI_PROF_ELAPSED_CYCLES);
             EXPECT_EQ(got[1].field_value.status, RDC_ST_BAD_PARAMETER);
             unwatch();
             EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
           },
           {{"RDC_FAKE_ROCP_AGENTS", "1"}});
}

// A helper whose agents have none of the GPUs' KFD ids fails the reads, and samples nothing.
TEST(RocpHelper, AHelperThatMapsNoGpuFailsTheReads) {
  in_child(2, {},
           [] {
             ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
             watch();
             const pid_t pid = helper();
             EXPECT_EQ(read_status(), RDC_ST_FAIL_LOAD_MODULE);
             EXPECT_TRUE(gone(pid));
             EXPECT_TRUE(logged("sample").empty());
             unwatch();
             EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
           },
           {{"RDC_FAKE_ROCP_GPU_ID_BASE", "0x9000"}});
}

// A profiler with more GPU agents than a message holds says so, and the reads fail.
TEST(RocpHelper, AProfilerWithMoreAgentsThanAMessageHoldsFailsTheReads) {
  in_child(1, {},
           [] {
             ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
             watch();
             const pid_t pid = helper();
             ASSERT_GT(pid, 0);
             EXPECT_EQ(read_status(), RDC_ST_MAX_LIMIT);
             EXPECT_TRUE(gone(pid));
             EXPECT_TRUE(logged("sample").empty());
             unwatch();
             EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
           },
           {{"RDC_FAKE_ROCP_AGENTS", std::to_string(ipc::kMaxAgents + 1)}});
}

// The helper holds the standard streams, fd 0 on /dev/null, and its socket, and no descriptor
// that the module's process leaves open across exec (an embedding program's file, say): it would
// keep that file, or a socket's peer, open while the helper runs. Without close_range(), as
// before Linux 5.9, it closes them through /proc/self/fd.
void expect_only_its_socket_and_the_standard_streams(bool without_close_range) {
  in_child(1, {}, [without_close_range] {
    if (without_close_range) {
      ASSERT_TRUE(filter_calls(kNoCloseRange)) << strerror(errno);
    }
    const int file = open("/dev/null", O_RDONLY);
    int pipe_fds[2] = {-1, -1};
    ASSERT_GE(file, 0);
    ASSERT_EQ(pipe(pipe_fds), 0);
    // The process's own stdin is not /dev/null: the helper's must be all the same.
    ASSERT_EQ(dup2(pipe_fds[0], STDIN_FILENO), STDIN_FILENO);
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    watch();
    ASSERT_EQ(read_status(), RDC_ST_OK);  // the helper has started
    const pid_t pid = helper();
    ASSERT_GT(pid, 0);
    const std::string fd_dir = "/proc/" + std::to_string(pid) + "/fd";
    std::set<std::string> fds;
    for (const auto& entry : std::filesystem::directory_iterator(fd_dir)) {
      fds.insert(entry.path().filename().string());
    }
    EXPECT_EQ(fds, (std::set<std::string>{"0", "1", "2", "3"}));
    EXPECT_EQ(std::filesystem::read_symlink(fd_dir + "/0").string(), "/dev/null");
    EXPECT_EQ(std::filesystem::read_symlink(fd_dir + "/3").string().rfind("socket:", 0), 0u);
    unwatch();
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
    close(file);
    close(pipe_fds[0]);
    close(pipe_fds[1]);
  });
}

TEST(RocpHelper, TheHelperHoldsOnlyItsSocketAndTheStandardStreams) {
  expect_only_its_socket_and_the_standard_streams(false);
}

TEST(RocpHelper, WithoutCloseRangeTheHelperHoldsOnlyItsSocketAndTheStandardStreams) {
  if (!can_filter_calls()) {
    GTEST_SKIP() << "this process cannot filter its system calls";
  }
  expect_only_its_socket_and_the_standard_streams(true);
}

// A helper that its system-call filter keeps from starting a profiler: the first read fails, the
// helper exits, and its profiler neither starts the runtime (hsa_init()) nor takes a sample.
void expect_a_helper_that_starts_no_profiler() {
  ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
  watch();
  const pid_t pid = helper();
  ASSERT_GT(pid, 0);
  EXPECT_EQ(read_status(), RDC_ST_FAIL_LOAD_MODULE);
  EXPECT_TRUE(gone(pid));
  EXPECT_EQ(logged("start").size(), 1u);
  EXPECT_EQ(logged("hsa_init"), std::vector<std::string>{});
  EXPECT_TRUE(logged("sample").empty());
  unwatch();
  EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
}

// A helper that can close the descriptors it inherited neither with close_range() nor through
// /proc/self/fd starts no profiler, and the reads fail: those could be an embedding program's
// files or sockets.
TEST(RocpHelper, AHelperThatCannotCloseWhatItInheritedFailsTheReads) {
  if (!can_filter_calls()) {
    GTEST_SKIP() << "this process cannot filter its system calls";
  }
  in_child(1, {}, [] {
    ASSERT_TRUE(filter_calls(kNoCloseRange | kNoDirectories)) << strerror(errno);
    expect_a_helper_that_starts_no_profiler();
  });
}

// So does one whose listing of /proc/self/fd fails: it cannot know what it still holds.
TEST(RocpHelper, AHelperWhoseListingOfItsDescriptorsFailsFailsTheReads) {
  if (!can_filter_calls()) {
    GTEST_SKIP() << "this process cannot filter its system calls";
  }
  in_child(1, {}, [] {
    ASSERT_TRUE(filter_calls(kNoCloseRange | kNoDirectoryReads)) << strerror(errno);
    expect_a_helper_that_starts_no_profiler();
  });
}

// A helper that cannot start the thread that ends it with its module starts no profiler, and the
// reads fail: a profiler call that never returns could otherwise keep the GPUs after the module
// is gone. The module itself then reaps the helper on the thread that stopped it.
TEST(RocpHelper, AHelperThatCannotWatchItsSocketFailsTheReads) {
  if (!can_filter_calls()) {
    GTEST_SKIP() << "this process cannot filter its system calls";
  }
  in_child(1, {}, [] {
    ASSERT_TRUE(filter_calls(kNoThreads)) << strerror(errno);
    expect_a_helper_that_starts_no_profiler();
  });
}

// A process whose standard descriptors are closed, as a daemon may leave them, keeps them closed:
// neither end of the helper's socket takes one. The helper has all three, on /dev/null.
TEST(RocpHelper, AProcessWithoutStandardStreamsKeepsThemClosed) {
  in_child(1, {}, [] {
    const int saved_out = dup(STDOUT_FILENO);
    const int saved_err = dup(STDERR_FILENO);
    ASSERT_GE(saved_out, 0);
    ASSERT_GE(saved_err, 0);
    fflush(nullptr);
    close(STDIN_FILENO);
    close(STDOUT_FILENO);
    close(STDERR_FILENO);
    const bool inited = rdc_module_init(0) == RDC_ST_OK;
    const bool watching = rdc_telemetry_fields_watch(kElapsed, 1) == RDC_ST_OK;
    const rdc_status_t status = read_status();
    bool closed = true;
    for (int fd = STDIN_FILENO; fd <= STDERR_FILENO; ++fd) {
      closed = closed && fcntl(fd, F_GETFD) == -1 && errno == EBADF;
    }
    const pid_t pid = helper();
    std::set<std::string> fds;
    std::vector<std::string> standard;
    if (pid > 0) {
      const std::string fd_dir = "/proc/" + std::to_string(pid) + "/fd";
      for (const auto& entry : std::filesystem::directory_iterator(fd_dir)) {
        fds.insert(entry.path().filename().string());
      }
      for (const char* fd : {"/0", "/1", "/2"}) {
        standard.push_back(std::filesystem::read_symlink(fd_dir + fd).string());
      }
    }
    dup2(saved_out, STDOUT_FILENO);
    dup2(saved_err, STDERR_FILENO);
    close(saved_out);
    close(saved_err);
    EXPECT_TRUE(inited);
    EXPECT_TRUE(watching);
    EXPECT_EQ(status, RDC_ST_OK);
    EXPECT_TRUE(closed);
    EXPECT_EQ(fds, (std::set<std::string>{"0", "1", "2", "3"}));
    EXPECT_EQ(standard, (std::vector<std::string>{"/dev/null", "/dev/null", "/dev/null"}));
    unwatch();
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
  });
}

// The helper's end of the socket is not descriptor 3 already when the helper starts: a spawn
// would dup2 it onto itself, which leaves it close-on-exec with RHEL 8's glibc 2.28, and the
// helper would start without its socket. Here fd 2 is closed and fd 3 is free, so that the socket
// pair takes descriptors 2 and 3, as a probe shows.
TEST(RocpHelper, TheHelpersEndOfTheSocketIsNotItsDescriptorAlready) {
  in_child(1, {}, [] {
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    const int saved_err = fcntl(STDERR_FILENO, F_DUPFD_CLOEXEC, 10);
    const int saved_3 = fcntl(3, F_GETFD) != -1 ? fcntl(3, F_DUPFD_CLOEXEC, 10) : -1;
    ASSERT_GE(saved_err, 0);
    fflush(nullptr);
    close(3);
    close(STDERR_FILENO);
    int probe[2] = {-1, -1};
    const bool made = socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, probe) == 0;
    close(probe[0]);
    close(probe[1]);
    g_dup2_onto_itself = 0;
    const bool watching = rdc_telemetry_fields_watch(kElapsed, 1) == RDC_ST_OK;
    dup2(saved_err, STDERR_FILENO);
    close(saved_err);
    if (saved_3 >= 0) {
      dup2(saved_3, 3);
      close(saved_3);
    }
    EXPECT_TRUE(made);
    EXPECT_EQ(probe[0], STDERR_FILENO);
    EXPECT_EQ(probe[1], 3);
    EXPECT_TRUE(watching);
    EXPECT_EQ(g_dup2_onto_itself, 0);
    EXPECT_EQ(read_status(), RDC_ST_OK);
    unwatch();
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
  });
}

// The helper starts with no signal blocked and none ignored but SIGPIPE, which it ignores itself,
// whatever the thread that starts it has: a host may block or ignore signals that the helper's
// libraries rely on.
TEST(RocpHelper, TheHelperStartsWithDefaultSignals) {
  in_child(1, {}, [] {
    sigset_t all;
    sigfillset(&all);
    sigdelset(&all, SIGALRM);  // which ends a case that hangs
    ASSERT_EQ(pthread_sigmask(SIG_BLOCK, &all, nullptr), 0);
    signal(SIGINT, SIG_IGN);
    signal(SIGTERM, SIG_IGN);
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    watch();
    ASSERT_EQ(read_status(), RDC_ST_OK);  // the helper has started
    std::ifstream status("/proc/" + std::to_string(helper()) + "/status");
    std::map<std::string, std::string> fields;
    for (std::string line; std::getline(status, line);) {
      const size_t colon = line.find(':');
      const size_t value = line.find_first_not_of(" \t", colon + 1);
      if (colon != std::string::npos && value != std::string::npos) {
        fields[line.substr(0, colon)] = line.substr(value);
      }
    }
    EXPECT_EQ(fields["SigBlk"], "0000000000000000");
    // Signals 1 to 31: glibc's posix_spawn() ignores its own internal ones (32 and 33) in the new
    // process, whatever the attributes say.
    EXPECT_EQ(std::stoull(fields["SigIgn"], nullptr, 16) & 0x7fffffffULL, 1ULL << (SIGPIPE - 1))
        << fields["SigIgn"];
    unwatch();
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
  });
}

// The helper runs its profiler without the tools library of rocprofiler v1, which would break
// rocprofiler-sdk, with on-demand queues, and in /, so that it holds no directory of its parent's.
TEST(RocpHelper, TheHelperRunsItsProfilerAsTheModuleDid) {
  in_child(1, {},
           [] {
             // The process runs in another directory than /, which the helper must not keep.
             ASSERT_EQ(chdir(std::filesystem::path(g_log).parent_path().c_str()), 0);
             ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
             watch();
             ASSERT_EQ(read_status(), RDC_ST_OK);
             const auto samples = logged("sample");
             ASSERT_EQ(samples.size(), 1u);
             EXPECT_NE(samples[0].find(" HSA_TOOLS_LIB=(unset) "), std::string::npos) << samples[0];
             EXPECT_NE(samples[0].find(" ROCPROFILER_ONDEMAND_QUEUE=1 "), std::string::npos)
                 << samples[0];
             ASSERT_GE(samples[0].size(), 6u);
             EXPECT_EQ(samples[0].substr(samples[0].size() - 6), " cwd=/") << samples[0];
             unwatch();
             EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
           },
           {{"HSA_TOOLS_LIB", "librocprofiler64.so.1"}});
}

// A process that ends without stopping its RDC handle, or that crashes, leaves no helper behind:
// the helper exits when the module's end of its socket closes with the process.
TEST(RocpHelper, TheHelperOfAModuleThatEndsExits) {
  in_child(1, {}, [] {
    // The helper's parent ends: the helper becomes this process's child, which it can reap.
    ASSERT_EQ(prctl(PR_SET_CHILD_SUBREAPER, 1), 0);
    int report[2] = {-1, -1};
    ASSERT_EQ(pipe2(report, O_CLOEXEC), 0);
    const pid_t module = fork();
    ASSERT_NE(module, -1);
    if (module == 0) {
      pid_t pid = -1;
      if (rdc_module_init(0) == RDC_ST_OK) {
        rdc_telemetry_fields_watch(kElapsed, 1);
        std::vector<rdc_gpu_field_value_t> got;
        rdc_telemetry_fields_value_get(kElapsed, 1, collect, &got);
        pid = helper();
      }
      if (write(report[1], &pid, sizeof(pid)) != sizeof(pid)) _exit(2);
      _exit(0);
    }
    close(report[1]);
    pid_t pid = -1;
    ASSERT_EQ(::read(report[0], &pid, sizeof(pid)), static_cast<ssize_t>(sizeof(pid)));
    close(report[0]);
    int status = 0;
    ASSERT_EQ(waitpid(module, &status, 0), module);
    ASSERT_GT(pid, 0);
    const Clock::time_point deadline = Clock::now() + scaled(10000);
    pid_t reaped = 0;
    while ((reaped = waitpid(pid, &status, WNOHANG)) == 0 && Clock::now() < deadline) {
      std::this_thread::sleep_for(milliseconds(10));
    }
    EXPECT_EQ(reaped, pid);
    EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << status;
  });
}

// A helper that breaks the protocol fails the reads, and is stopped.
void expect_a_bad_helper_fails(const char* mode, rdc_status_t expected) {
  in_child(1, {},
           [mode, expected] {
             g_helper = this_program();
             if (std::string(mode) == "silent") g_timeouts.start = milliseconds(1000);
             ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
             watch();
             const pid_t pid = helper();
             ASSERT_GT(pid, 0);
             EXPECT_EQ(read_status(), expected);
             EXPECT_EQ(helper(), -1);
             EXPECT_TRUE(gone(pid));
             unwatch();
             EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
           },
           {{"RDC_TEST_BAD_HELPER", mode}});
}

TEST(RocpHelper, AHelperThatDoesNotStartInTimeFailsTheReads) {
  expect_a_bad_helper_fails("silent", RDC_ST_FAIL_LOAD_MODULE);
}

TEST(RocpHelper, AHelperOfAnotherVersionFailsTheReads) {
  expect_a_bad_helper_fails("version", RDC_ST_FAIL_LOAD_MODULE);
}

TEST(RocpHelper, AReplyForAnotherFieldFailsTheRead) {
  expect_a_bad_helper_fails("wrong-field", RDC_ST_UNKNOWN_ERROR);
}

TEST(RocpHelper, AReplyWithAResultMissingFailsTheRead) {
  expect_a_bad_helper_fails("short", RDC_ST_UNKNOWN_ERROR);
}

// The module keeps its own GPU table, which stays loaded across rdc_shutdown() and rdc_init().
// The destroy that gives back the last init drops the profiler, and the init after it lists the
// GPUs again, of the AMD SMI session that is open then.
TEST(RocpHelper, AnInitAfterTheLastDestroyListsTheGpusAgain) {
  in_child(1, {}, [] {
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    const auto first = amd::rdc::get_flat_gpu_table();
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    EXPECT_NE(amd::rdc::get_flat_gpu_table(), first);
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
  });
}

// Each RDC handle calls the module's init when it starts and its destroy when it stops. A handle
// that starts while another runs shares its helper and its GPU table, and the helper runs until
// no handle watches profiling fields; the last destroy drops the client.
TEST(RocpHelper, HandlesThatRunAtTheSameTimeShareOneHelper) {
  in_child(1, {}, [] {
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);  // the first handle
    watch();
    EXPECT_EQ(read_status(), RDC_ST_OK);
    const pid_t pid = helper();
    const auto table = amd::rdc::get_flat_gpu_table();
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);  // a second handle
    EXPECT_EQ(amd::rdc::get_flat_gpu_table(), table);
    watch();
    unwatch();                                   // the first stops watching
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);  // and stops
    EXPECT_EQ(read_status(), RDC_ST_OK);
    EXPECT_EQ(helper(), pid);
    unwatch();  // the second stops watching
    EXPECT_EQ(helper(), -1);
    EXPECT_TRUE(gone(pid));
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);  // and stops
    read({kElapsed[0]}, RDC_ST_FAIL_LOAD_MODULE);
    EXPECT_EQ(logged("start").size(), 1u);
  });
}

// The last destroy stops the helper and waits for it: one that does not exit (here it is stopped
// by SIGSTOP) is killed after Timeouts::exit, and is gone when the destroy returns.
TEST(RocpHelper, TheLastDestroyKillsAHelperThatDoesNotExit) {
  in_child(1, {}, [] {
    g_timeouts.exit = milliseconds(500);
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    watch();
    ASSERT_EQ(read_status(), RDC_ST_OK);
    const pid_t pid = helper();
    ASSERT_GT(pid, 0);
    ASSERT_NO_FATAL_FAILURE(stop_helper(pid));
    const Clock::time_point start = Clock::now();
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
    EXPECT_GE(Clock::now() - start, milliseconds(500));
    EXPECT_TRUE(gone(pid, milliseconds(0)));
  });
}

// Handles on threads of their own that all watch and then read at once: they share one helper,
// and every read gets the value of its own GPU.
TEST(RocpHelper, HandlesThatReadAtTheSameTimeShareOneHelper) {
  in_child(2, {}, [] {
    constexpr uint32_t kThreads = 8;
    constexpr uint32_t kReads = 2;  // each read samples for a while, one at a time
    const double expected[] = {rdc_fake_rocp::value_of(0, "GRBM_COUNT"),
                               rdc_fake_rocp::value_of(1, "GRBM_COUNT")};
    std::atomic<uint32_t> started{0};
    std::atomic<uint32_t> failures{0};
    std::vector<std::thread> pool;
    for (uint32_t t = 0; t < kThreads; ++t) {
      pool.emplace_back([&, gpu = t % 2] {
        rdc_gpu_field_t field[] = {{gpu, RDC_FI_PROF_ELAPSED_CYCLES}};
        if (rdc_module_init(0) != RDC_ST_OK) ++failures;
        if (rdc_telemetry_fields_watch(field, 1) != RDC_ST_OK) ++failures;
        ++started;
        while (started < kThreads) std::this_thread::yield();  // no thread reads before all watch
        for (uint32_t i = 0; i < kReads; ++i) {
          std::vector<rdc_gpu_field_value_t> got;
          if (rdc_telemetry_fields_value_get(field, 1, collect, &got) != RDC_ST_OK ||
              got.size() != 1 || got[0].field_value.status != RDC_ST_OK ||
              got[0].field_value.value.dbl != expected[gpu]) {
            ++failures;
          }
        }
        if (rdc_telemetry_fields_unwatch(field, 1) != RDC_ST_OK) ++failures;
        if (rdc_module_destroy() != RDC_ST_OK) ++failures;
      });
    }
    for (auto& thread : pool) thread.join();
    EXPECT_EQ(failures, 0u);
    EXPECT_EQ(logged("start").size(), 1u);
  });
}

// Threads that each start and stop their own handle over and over, as when each thread of a
// program opens its own embedded RDC handle. Every call succeeds. With another handle watching
// and reading the whole time, they share its helper; with none, no helper starts and nothing is
// left after the last stop.
void start_and_stop_on_threads(uint32_t threads, uint32_t cycles, std::atomic<uint32_t>* failures,
                               const std::function<void()>& meanwhile) {
  std::atomic<uint32_t> running{threads};
  std::vector<std::thread> pool;
  for (uint32_t t = 0; t < threads; ++t) {
    pool.emplace_back([&] {
      std::vector<uint32_t> ids(MAX_NUM_FIELDS);
      for (uint32_t i = 0; i < cycles; ++i) {
        uint32_t count = 0;
        if (rdc_module_init(0) != RDC_ST_OK) ++*failures;
        if (rdc_telemetry_fields_query(ids.data(), &count) != RDC_ST_OK || count == 0) ++*failures;
        if (rdc_module_destroy() != RDC_ST_OK) ++*failures;
      }
      --running;
    });
  }
  do {
    meanwhile();
  } while (running > 0);
  for (auto& thread : pool) thread.join();
}

TEST(RocpHelper, HandlesThatStartAndStopOnManyThreadsShareTheHelperOfAReadingHandle) {
  in_child(1, {}, [] {
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);  // the reading handle
    watch();
    std::atomic<uint32_t> failures{0};
    uint32_t reads = 0;
    start_and_stop_on_threads(8, 500, &failures, [&] {
      EXPECT_EQ(read_status(), RDC_ST_OK);
      ++reads;
    });
    EXPECT_EQ(failures, 0u);
    EXPECT_GT(reads, 0u);
    const pid_t pid = helper();
    EXPECT_GT(pid, 0);
    unwatch();
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
    EXPECT_TRUE(gone(pid));
    EXPECT_EQ(logged("start").size(), 1u);
  });
}

TEST(RocpHelper, HandlesThatStartAndStopOnManyThreadsLeaveNothing) {
  in_child(1, {}, [] {
    std::atomic<uint32_t> failures{0};
    start_and_stop_on_threads(8, 2000, &failures, [] { std::this_thread::yield(); });
    EXPECT_EQ(failures, 0u);
    std::vector<uint32_t> ids(MAX_NUM_FIELDS);
    uint32_t count = 0;
    EXPECT_EQ(rdc_telemetry_fields_query(ids.data(), &count), RDC_ST_FAIL_LOAD_MODULE);
    EXPECT_TRUE(logged("start").empty());
  });
}

// Each GPU's values carry the time its sampling ended, also when they are handed over in two
// parts (the module hands over 16 values at a time). The helper samples the GPUs one after
// another, each for a window per counter profile; stamped with the time the read started, a later
// GPU's values looked older than they were, and the cache dropped them early.
TEST(RocpHelper, EachGpusValuesCarryTheTimeItsSamplingEnded) {
  in_child(2, {}, [] {
    // One field more on GPU 0 than the module hands over at once.
    const rdc_field_t gpu0_fields[] = {
        RDC_FI_PROF_CPC_CPC_STAT_BUSY,
        RDC_FI_PROF_CPC_CPC_STAT_IDLE,
        RDC_FI_PROF_CPC_CPC_STAT_STALL,
        RDC_FI_PROF_CPC_CPC_TCIU_BUSY,
        RDC_FI_PROF_CPC_CPC_TCIU_IDLE,
        RDC_FI_PROF_CPC_CPC_UTCL2IU_BUSY,
        RDC_FI_PROF_CPC_CPC_UTCL2IU_IDLE,
        RDC_FI_PROF_CPC_CPC_UTCL2IU_STALL,
        RDC_FI_PROF_CPC_ME1_BUSY_FOR_PACKET_DECODE,
        RDC_FI_PROF_CPC_ME1_DC0_SPI_BUSY,
        RDC_FI_PROF_CPC_UTCL1_STALL_ON_TRANSLATION,
        RDC_FI_PROF_CPC_ALWAYS_COUNT,
        RDC_FI_PROF_CPC_ADC_VALID_CHUNK_NOT_AVAIL,
        RDC_FI_PROF_CPC_ADC_DISPATCH_ALLOC_DONE,
        RDC_FI_PROF_CPC_ADC_VALID_CHUNK_END,
        RDC_FI_PROF_CPC_SYNC_FIFO_FULL_LEVEL,
        RDC_FI_PROF_CPC_SYNC_FIFO_FULL,
    };
    std::vector<rdc_gpu_field_t> fields;
    for (const rdc_field_t field : gpu0_fields) fields.push_back({0, field});
    fields.push_back({1, RDC_FI_PROF_ACTIVE_CYCLES});
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    watch();
    ASSERT_EQ(read_status(), RDC_ST_OK);  // the helper has started

    const auto now_ms = [] {
      return static_cast<uint64_t>(std::chrono::duration_cast<milliseconds>(
                                       std::chrono::system_clock::now().time_since_epoch())
                                       .count());
    };
    const uint64_t start = now_ms();
    const auto delivered = read(fields);
    const uint64_t end = now_ms();

    ASSERT_EQ(delivered.size(), fields.size());
    const uint64_t window_ms = 100;  // the profiler's shortest window
    const uint64_t gpu0_ts = delivered[0].field_value.ts;
    // GPU 0's sampling ended at least a window after the read started, GPU 1's at least a window
    // after GPU 0's.
    EXPECT_GE(gpu0_ts, start + window_ms);
    for (const auto& value : delivered) {
      EXPECT_EQ(value.field_value.status, RDC_ST_OK) << value.field_value.field_id;
      if (value.gpu_index == 0) {
        EXPECT_EQ(value.field_value.ts, gpu0_ts) << value.field_value.field_id;
      } else {
        EXPECT_GE(value.field_value.ts, gpu0_ts + window_ms);
        EXPECT_LE(value.field_value.ts, end);
      }
    }
    unwatch();
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
  });
}

// RdcRocpLib, which loads the module for each RDC handle.

// A handle that watches no profiling field starts no helper with its reads.
TEST(RocpHelper, AHandleThatWatchesNothingStartsNoHelper) {
  in_child(1, {}, [] {
    amd::rdc::RdcRocpLib handle;
    std::vector<rdc_gpu_field_value_t> got;
    EXPECT_EQ(handle.rdc_telemetry_fields_value_get(kElapsed, 1, collect, &got), RDC_ST_OK);
    EXPECT_TRUE(got.empty());
    EXPECT_EQ(helper(), -1);
    EXPECT_TRUE(logged("start").empty());
  });
}

// A watch replaces the handle's watched fields, as the watch table passes all of them: after a
// watch of fewer fields, the unwatch of those ends the handle's watch.
TEST(RocpHelper, AWatchReplacesTheHandlesFields) {
  in_child(1, {}, [] {
    rdc_gpu_field_t both[] = {{0, RDC_FI_PROF_ELAPSED_CYCLES}, {0, RDC_FI_PROF_ACTIVE_WAVES}};
    amd::rdc::RdcRocpLib handle;
    ASSERT_EQ(handle.rdc_telemetry_fields_watch(both, 2), RDC_ST_OK);
    const pid_t pid = helper();
    ASSERT_GT(pid, 0);
    ASSERT_EQ(handle.rdc_telemetry_fields_watch(both, 1), RDC_ST_OK);
    ASSERT_EQ(handle.rdc_telemetry_fields_unwatch(both, 1), RDC_ST_OK);
    EXPECT_EQ(helper(), -1);
    EXPECT_TRUE(gone(pid));
  });
}

// A watch of no profiling field ends the handle's watch, as the unwatch of its last one does.
TEST(RocpHelper, AWatchOfNoFieldEndsTheHandlesWatch) {
  in_child(1, {}, [] {
    amd::rdc::RdcRocpLib handle;
    amd::rdc::RdcRocpLib other;
    ASSERT_EQ(handle.rdc_telemetry_fields_watch(kElapsed, 1), RDC_ST_OK);
    const pid_t pid = helper();
    ASSERT_GT(pid, 0);
    ASSERT_EQ(handle.rdc_telemetry_fields_watch(kElapsed, 0), RDC_ST_OK);
    EXPECT_EQ(helper(), -1);
    EXPECT_TRUE(gone(pid));
    // The handle's watch has ended: what it does next leaves another handle's watch alone.
    ASSERT_EQ(other.rdc_telemetry_fields_watch(kElapsed, 1), RDC_ST_OK);
    const pid_t second = helper();
    ASSERT_GT(second, 0);
    ASSERT_EQ(handle.rdc_telemetry_fields_watch(kElapsed, 0), RDC_ST_OK);
    ASSERT_EQ(handle.rdc_telemetry_fields_unwatch(kElapsed, 1), RDC_ST_OK);
    EXPECT_EQ(helper(), second);
    EXPECT_NE(second, pid);
  });
}

// The unwatch of a handle that watches nothing leaves the other handles' watch alone.
TEST(RocpHelper, AnUnwatchOfAHandleThatWatchesNothingKeepsTheHelper) {
  in_child(1, {}, [] {
    amd::rdc::RdcRocpLib first;
    amd::rdc::RdcRocpLib second;
    ASSERT_EQ(first.rdc_telemetry_fields_watch(kElapsed, 1), RDC_ST_OK);
    const pid_t pid = helper();
    ASSERT_GT(pid, 0);
    ASSERT_EQ(second.rdc_telemetry_fields_unwatch(kElapsed, 1), RDC_ST_OK);
    EXPECT_EQ(helper(), pid);
    ASSERT_EQ(first.rdc_telemetry_fields_unwatch(kElapsed, 1), RDC_ST_OK);
    EXPECT_EQ(helper(), -1);
    EXPECT_TRUE(gone(pid));
  });
}

// The watch table passes a handle's watched fields to each watch, and the fields it stops
// watching to each unwatch. The helper runs while any handle watches a profiling field: not
// after the unwatch of a field that another handle, or another of the handle's fields, still
// needs.
TEST(RocpHelper, TheHelperRunsWhileAnyHandleWatchesAProfilingField) {
  in_child(1, {}, [] {
    rdc_gpu_field_t elapsed[] = {{0, RDC_FI_PROF_ELAPSED_CYCLES}};
    rdc_gpu_field_t both[] = {{0, RDC_FI_PROF_ELAPSED_CYCLES}, {0, RDC_FI_PROF_ACTIVE_WAVES}};
    rdc_gpu_field_t waves[] = {{0, RDC_FI_PROF_ACTIVE_WAVES}};
    amd::rdc::RdcRocpLib first;
    amd::rdc::RdcRocpLib second;
    ASSERT_EQ(first.rdc_telemetry_fields_watch(elapsed, 1), RDC_ST_OK);
    const pid_t pid = helper();
    ASSERT_GT(pid, 0);
    ASSERT_EQ(first.rdc_telemetry_fields_watch(both, 2), RDC_ST_OK);
    ASSERT_EQ(first.rdc_telemetry_fields_unwatch(elapsed, 1), RDC_ST_OK);
    EXPECT_EQ(helper(), pid);  // the first still watches its other field
    ASSERT_EQ(second.rdc_telemetry_fields_watch(elapsed, 1), RDC_ST_OK);
    ASSERT_EQ(first.rdc_telemetry_fields_unwatch(waves, 1), RDC_ST_OK);
    EXPECT_EQ(helper(), pid);  // the second still watches
    ASSERT_EQ(second.rdc_telemetry_fields_unwatch(elapsed, 1), RDC_ST_OK);
    EXPECT_EQ(helper(), -1);
    EXPECT_TRUE(gone(pid));
    EXPECT_EQ(logged("start").size(), 1u);
  });
}

// RdcRocpLib loads the module for a handle and destroys it when the handle stops: it gives back
// the watch and the reference that the module's init took, and none for an init that took none.
TEST(RocpHelper, AHandleThatStopsGivesTheModuleBackItsReference) {
  in_child(1, {}, [] {
    std::vector<rdc_gpu_field_value_t> got;
    pid_t pid = -1;
    {
      amd::rdc::RdcRocpLib first;
      ASSERT_EQ(first.rdc_telemetry_fields_watch(kElapsed, 1), RDC_ST_OK);
      EXPECT_EQ(first.rdc_telemetry_fields_value_get(kElapsed, 1, collect, &got), RDC_ST_OK);
      pid = helper();
      {
        setenv("RDC_DISABLE_ROCP", "1", 1);
        amd::rdc::RdcRocpLib disabled;  // its init takes no reference
        unsetenv("RDC_DISABLE_ROCP");
      }
      {
        amd::rdc::RdcRocpLib second;
        ASSERT_EQ(second.rdc_telemetry_fields_watch(kElapsed, 1), RDC_ST_OK);
        EXPECT_EQ(second.rdc_telemetry_fields_value_get(kElapsed, 1, collect, &got), RDC_ST_OK);
      }  // stops while it watches: its watch goes with it
      EXPECT_EQ(first.rdc_telemetry_fields_value_get(kElapsed, 1, collect, &got), RDC_ST_OK);
      EXPECT_EQ(helper(), pid);
      ASSERT_EQ(first.rdc_telemetry_fields_unwatch(kElapsed, 1), RDC_ST_OK);
      EXPECT_EQ(helper(), -1);  // no handle watches any more
      EXPECT_TRUE(gone(pid));
      ASSERT_EQ(first.rdc_telemetry_fields_watch(kElapsed, 1), RDC_ST_OK);
      pid = helper();
      EXPECT_GT(pid, 0);
    }  // the last handle stops while it watches
    EXPECT_TRUE(gone(pid));
    EXPECT_EQ(logged("start").size(), 2u);
    EXPECT_EQ(rdc_telemetry_fields_value_get(kElapsed, 1, collect, &got), RDC_ST_FAIL_LOAD_MODULE);
    ASSERT_EQ(got.size(), 3u);
    for (const auto& value : got) EXPECT_EQ(value.field_value.status, RDC_ST_OK);
  });
}

// The protocol.

ipc::Hello a_hello() {
  ipc::Hello hello;
  hello.status = RDC_ST_OK;
  hello.gpu_ids = {0x1234, 0x1235};
  return hello;
}

ipc::Sample a_sample() {
  ipc::Sample sample;
  sample.agent_index = 1;
  sample.fields = {RDC_FI_PROF_ELAPSED_CYCLES, RDC_FI_PROF_ACTIVE_WAVES};
  return sample;
}

ipc::SampleReply a_reply() {
  ipc::SampleReply reply;
  reply.results.resize(2);
  reply.results[0].field_id = RDC_FI_PROF_ELAPSED_CYCLES;
  reply.results[0].type = DOUBLE;
  reply.results[0].value.dbl = 1.5;
  reply.results[1].field_id = RDC_FI_PROF_ACTIVE_WAVES;
  reply.results[1].status = RDC_ST_NOT_SUPPORTED;
  reply.results[1].type = INTEGER;
  reply.results[1].value.l_int = -7;
  return reply;
}

TEST(RocpProtocol, EachMessageDecodesAsItWasEncoded) {
  ipc::Hello hello;
  ASSERT_TRUE(ipc::decode(ipc::encode(a_hello()), &hello));
  EXPECT_EQ(hello.status, RDC_ST_OK);
  EXPECT_EQ(hello.gpu_ids, (std::vector<uint64_t>{0x1234, 0x1235}));

  ipc::Sample sample;
  ASSERT_TRUE(ipc::decode(ipc::encode(a_sample()), &sample));
  EXPECT_EQ(sample.agent_index, 1u);
  EXPECT_EQ(sample.fields, a_sample().fields);

  ipc::SampleReply reply;
  ASSERT_TRUE(ipc::decode(ipc::encode(a_reply()), &reply));
  ASSERT_EQ(reply.results.size(), 2u);
  EXPECT_EQ(reply.results[0].field_id, static_cast<uint32_t>(RDC_FI_PROF_ELAPSED_CYCLES));
  EXPECT_EQ(reply.results[0].value.dbl, 1.5);
  EXPECT_EQ(reply.results[1].status, RDC_ST_NOT_SUPPORTED);
  EXPECT_EQ(reply.results[1].type, static_cast<uint32_t>(INTEGER));
  EXPECT_EQ(reply.results[1].value.l_int, -7);

  ipc::Hello failed;
  failed.status = RDC_ST_FAIL_LOAD_MODULE;
  ASSERT_TRUE(ipc::decode(ipc::encode(failed), &hello));
  EXPECT_EQ(hello.status, RDC_ST_FAIL_LOAD_MODULE);
  EXPECT_TRUE(hello.gpu_ids.empty());
}

// Each decode takes only a whole packet of its own type and version: not one of another type, a
// part of one, or one with bytes after it.
TEST(RocpProtocol, OnlyAWholePacketOfItsTypeAndVersionDecodes) {
  const std::vector<std::vector<uint8_t>> packets = {
      ipc::encode(a_hello()), ipc::encode(a_sample()), ipc::encode(a_reply())};
  const auto decodes = [](size_t type, const std::vector<uint8_t>& packet) {
    ipc::Hello hello;
    ipc::Sample sample;
    ipc::SampleReply reply;
    return type == 0   ? ipc::decode(packet, &hello)
           : type == 1 ? ipc::decode(packet, &sample)
                       : ipc::decode(packet, &reply);
  };
  for (size_t type = 0; type < packets.size(); ++type) {
    for (size_t other = 0; other < packets.size(); ++other) {
      EXPECT_EQ(decodes(type, packets[other]), type == other) << type << " " << other;
    }
    const std::vector<uint8_t>& packet = packets[type];
    for (size_t size = 0; size < packet.size(); ++size) {
      EXPECT_FALSE(decodes(type, {packet.begin(), packet.begin() + size})) << type << " " << size;
    }
    std::vector<uint8_t> longer = packet;
    longer.push_back(0);
    EXPECT_FALSE(decodes(type, longer)) << type;
    for (const size_t byte : {0, 4, 12}) {  // the magic, the version, the reserved field
      std::vector<uint8_t> changed = packet;
      changed[byte] ^= 1;
      EXPECT_FALSE(decodes(type, changed)) << type << " " << byte;
    }
  }
}

// Counts up to their bounds decode; counts above them, and a result of another type or with a
// reserved field that is not 0, do not.
TEST(RocpProtocol, ACountAboveItsBoundOrAnotherTypeDoesNotDecode) {
  ipc::Hello hello = a_hello();
  ipc::Hello hello_out;
  hello.gpu_ids.resize(ipc::kMaxAgents, 0x1234);
  EXPECT_TRUE(ipc::decode(ipc::encode(hello), &hello_out));
  hello.gpu_ids.push_back(0x1234);
  EXPECT_FALSE(ipc::decode(ipc::encode(hello), &hello_out));

  ipc::Sample sample = a_sample();
  ipc::Sample sample_out;
  sample.fields.resize(ipc::kMaxFields, RDC_FI_PROF_ELAPSED_CYCLES);
  EXPECT_TRUE(ipc::decode(ipc::encode(sample), &sample_out));
  sample.fields.push_back(RDC_FI_PROF_ELAPSED_CYCLES);
  EXPECT_FALSE(ipc::decode(ipc::encode(sample), &sample_out));

  ipc::SampleReply reply = a_reply();
  ipc::SampleReply reply_out;
  reply.results.resize(ipc::kMaxFields, reply.results[0]);
  EXPECT_TRUE(ipc::decode(ipc::encode(reply), &reply_out));
  reply.results.push_back(reply.results[0]);
  EXPECT_FALSE(ipc::decode(ipc::encode(reply), &reply_out));
  reply = a_reply();
  reply.results[1].type = BLOB;
  EXPECT_FALSE(ipc::decode(ipc::encode(reply), &reply_out));
  reply = a_reply();
  reply.results[1].reserved = 1;
  EXPECT_FALSE(ipc::decode(ipc::encode(reply), &reply_out));
}

// Any byte of a packet changed to any value decodes or not, reads nothing outside the packet (a
// build with AddressSanitizer reports it if it does), and a packet that decodes is the encoding of
// what it decodes to: no byte of it is ignored.
TEST(RocpProtocol, AnyChangedByteIsSafeToDecode) {
  ipc::Hello hello;
  ipc::Sample sample;
  ipc::SampleReply reply;
  for (const auto& packet :
       {ipc::encode(a_hello()), ipc::encode(a_sample()), ipc::encode(a_reply())}) {
    for (size_t byte = 0; byte < packet.size(); ++byte) {
      for (const uint8_t value : {0x00, 0x01, 0x7f, 0x80, 0xff}) {
        std::vector<uint8_t> changed = packet;
        changed[byte] = value;
        if (ipc::decode(changed, &hello)) {
          EXPECT_EQ(ipc::encode(hello), changed) << byte;
        }
        if (ipc::decode(changed, &sample)) {
          EXPECT_EQ(ipc::encode(sample), changed) << byte;
        }
        if (ipc::decode(changed, &reply)) {
          EXPECT_EQ(ipc::encode(reply), changed) << byte;
        }
      }
    }
  }
}

// The socket: a packet arrives whole; a wait with nothing to read ends at its time; a packet
// larger than any message is an error; a peer that is gone ends the session; a send to a peer that
// is gone fails without SIGPIPE, which would end the process.
TEST(RocpProtocol, PacketsArriveWholeAndEveryEndIsSeen) {
  int fds[2] = {-1, -1};
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, fds), 0);
  std::vector<uint8_t> packet;
  const std::vector<uint8_t> sent = ipc::encode(a_reply());
  ASSERT_TRUE(ipc::send_packet(fds[0], sent));
  ASSERT_EQ(ipc::receive_packet(fds[1], 1000, &packet), ipc::ReceiveStatus::kPacket);
  EXPECT_EQ(packet, sent);

  const Clock::time_point start = Clock::now();
  EXPECT_EQ(ipc::receive_packet(fds[1], 100, &packet), ipc::ReceiveStatus::kTimeout);
  EXPECT_GE(Clock::now() - start, milliseconds(100));

  EXPECT_FALSE(ipc::send_packet(fds[0], std::vector<uint8_t>(ipc::kMaxMessageSize + 1)));
  const std::vector<uint8_t> large(ipc::kMaxMessageSize + 1, 0);
  ASSERT_EQ(send(fds[0], large.data(), large.size(), 0), static_cast<ssize_t>(large.size()));
  EXPECT_EQ(ipc::receive_packet(fds[1], 1000, &packet), ipc::ReceiveStatus::kError);

  close(fds[0]);
  EXPECT_EQ(ipc::receive_packet(fds[1], 1000, &packet), ipc::ReceiveStatus::kClosed);
  EXPECT_FALSE(ipc::send_packet(fds[1], sent));
  close(fds[1]);
}

}  // namespace
