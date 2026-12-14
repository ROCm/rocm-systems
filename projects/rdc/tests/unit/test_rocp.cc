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

// The ROCp module (RdcRocpBase, its counter sampler and the module API of RdcTelemetryLib.cc)
// against the link-time fake of rocprofiler-sdk and HSA in fake_rocprofiler.cc, with the fake
// AMD SMI for the GPU table, and RdcRocpLib, which loads the module for each RDC handle. The
// module and both fakes keep process-wide state, and the fake AMD SMI reads its knobs once per
// process, so each case runs in a child process.

#include <dlfcn.h>
#include <gtest/gtest.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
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

extern char** environ;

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

}  // namespace rdc
}  // namespace amd

namespace {

using amd::rdc::RdcRocpBase;
using rdc_fake_rocp::Call;

// Runs body in a child process with an AMD SMI session over `gpus` fake GPUs and the fake
// profiler that config describes. The test fails unless the child exits 0; a failure of its
// own makes it exit 1, and a crash shows as its signal in the wait status.
void in_child(uint32_t gpus, const rdc_fake_rocp::Config& config,
              const std::function<void()>& body) {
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
    setenv("RDC_FAKE_GPUS", std::to_string(gpus).c_str(), 1);
    // rocprofiler_configure() logs to this stream instead of a file in the working directory.
    setenv("ROCPROFILER_SAMPLE_OUTPUT_FILE", "stderr", 1);
    // rdc_module_init() takes the metrics path from here instead of searching for the SDK.
    setenv("ROCPROFILER_METRICS_PATH", "/nonexistent", 1);
    unsetenv("RDC_DISABLE_ROCP");
    try {
      amd::rdc::SmiSession session;
      rdc_fake_rocp::configure(config);
      body();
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

// One field of one GPU through the bulk read: its return, the field's status and its value.
struct Read {
  rdc_status_t status = RDC_ST_UNKNOWN_ERROR;
  rdc_status_t field_status = RDC_ST_UNKNOWN_ERROR;
  double value = NAN;
};

Read bulk(RdcRocpBase& rocp, uint32_t gpu, rdc_field_t field) {
  std::vector<rdc_field_value_data> values;
  std::vector<rdc_field_type_t> types;
  std::vector<rdc_status_t> statuses;
  Read r;
  r.status = rocp.rocp_lookup_bulk({{gpu, field}}, values, types, statuses);
  if (!statuses.empty()) r.field_status = statuses[0];
  if (!values.empty()) r.value = values[0].dbl;
  return r;
}

rdc_status_t lookup(RdcRocpBase& rocp, uint32_t gpu, rdc_field_t field, double* value) {
  rdc_field_value_data data = {};
  rdc_field_type_t type = INTEGER;
  const rdc_status_t status = rocp.rocp_lookup({gpu, field}, &data, &type);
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

// A read whose sample fails gives no value, not the previous read's, which was another GPU's.
TEST(Rocp, AFailedSampleGivesNoValueOfAnotherGpu) {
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

rdc_status_t collect(rdc_gpu_field_value_t* values, uint32_t count, void* user_data) {
  auto* out = static_cast<std::vector<rdc_gpu_field_value_t>*>(user_data);
  out->insert(out->end(), values, values + count);
  return RDC_ST_OK;
}

// The module's value get passes every field to the callback, a GPU's whose read failed with
// its status, so that the watch table records the attempt. GPU 1 has no profiler agent here.
TEST(Rocp, AGpuWhoseReadFailsReachesTheCallback) {
  rdc_fake_rocp::Config config;
  config.agents = 1;
  in_child(2, config, [] {
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    rdc_gpu_field_t fields[] = {{0, RDC_FI_PROF_ELAPSED_CYCLES}, {1, RDC_FI_PROF_ELAPSED_CYCLES}};
    std::vector<rdc_gpu_field_value_t> got;
    EXPECT_EQ(rdc_telemetry_fields_value_get(fields, 2, collect, &got), RDC_ST_OK);
    ASSERT_EQ(got.size(), 2u);
    EXPECT_EQ(got[0].gpu_index, 0u);
    EXPECT_EQ(got[0].field_value.field_id, RDC_FI_PROF_ELAPSED_CYCLES);
    EXPECT_EQ(got[0].field_value.status, RDC_ST_OK);
    EXPECT_EQ(got[1].gpu_index, 1u);
    EXPECT_EQ(got[1].field_value.field_id, RDC_FI_PROF_ELAPSED_CYCLES);
    EXPECT_EQ(got[1].field_value.status, RDC_ST_BAD_PARAMETER);  // no profiler agent for GPU 1
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
  });
}

// A profiler whose hsa_init() fails fails every read with a status, throws nothing (nothing
// on the update thread's way catches), does not try again, and gives back no reference it did
// not take.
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

// A later registration of the module, which rocprofiler-sdk does not make today, replaces the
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

// A profiler that maps no GPU to an agent, as when no agent has the KFD id of a GPU, fails its
// start: every read would miss the map.
TEST(Rocp, AProfilerThatMapsNoGpuFailsTheReads) {
  rdc_fake_rocp::Config config;
  config.gpu_id_base = 0x9000;
  in_child(2, config, [] {
    {
      RdcRocpBase rocp;
      for (int i = 0; i < 2; ++i) {
        const Read r = bulk(rocp, 0, RDC_FI_PROF_ELAPSED_CYCLES);
        EXPECT_EQ(r.status, RDC_ST_FAIL_LOAD_MODULE);
        EXPECT_EQ(r.field_status, RDC_ST_FAIL_LOAD_MODULE);
      }
      double value = 0;
      EXPECT_EQ(lookup(rocp, 0, RDC_FI_PROF_ELAPSED_CYCLES, &value), RDC_ST_FAIL_LOAD_MODULE);
      EXPECT_EQ(rdc_fake_rocp::calls(Call::Sample), 0u);
    }
    EXPECT_EQ(rdc_fake_rocp::hsa_shut_downs(), 1u);
  });
}

// The module keeps its own GPU table, which stays loaded across rdc_shutdown() and rdc_init().
// The destroy that gives back the last init drops the profiler, and the init after it lists the
// GPUs again, of the AMD SMI session that is open then.
TEST(Rocp, AnInitAfterTheLastDestroyListsTheGpusAgain) {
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
// that starts while another runs shares its profiler and its GPU table, and the profiler stays
// until the last of them stops.
TEST(Rocp, HandlesThatRunAtTheSameTimeShareOneProfiler) {
  in_child(1, {}, [] {
    rdc_gpu_field_t field[] = {{0, RDC_FI_PROF_ELAPSED_CYCLES}};
    std::vector<rdc_gpu_field_value_t> got;
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);  // the first handle
    EXPECT_EQ(rdc_telemetry_fields_value_get(field, 1, collect, &got), RDC_ST_OK);
    const auto table = amd::rdc::get_flat_gpu_table();
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);  // a second handle
    EXPECT_EQ(amd::rdc::get_flat_gpu_table(), table);
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);  // the first stops
    EXPECT_EQ(rdc_telemetry_fields_value_get(field, 1, collect, &got), RDC_ST_OK);
    EXPECT_EQ(rdc_fake_rocp::hsa_inits(), 1u);  // the profiler the first read started
    EXPECT_EQ(rdc_fake_rocp::hsa_shut_downs(), 0u);
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);  // the second stops
    EXPECT_EQ(rdc_fake_rocp::hsa_shut_downs(), 1u);
    EXPECT_EQ(rdc_telemetry_fields_value_get(field, 1, collect, &got), RDC_ST_FAIL_LOAD_MODULE);
    ASSERT_EQ(got.size(), 2u);
    EXPECT_EQ(got[0].field_value.status, RDC_ST_OK);
    EXPECT_EQ(got[1].field_value.status, RDC_ST_OK);
  });
}

// An init that comes while the last destroy drops the profiler waits until it is dropped, so that
// making one profiler and dropping another never overlap. The fake's hsa_shut_down() starts the
// init and, once it runs, gives it time to finish if nothing holds it back.
TEST(Rocp, AnInitDuringTheLastDestroyWaitsForIt) {
  in_child(1, {}, [] {
    rdc_gpu_field_t field[] = {{0, RDC_FI_PROF_ELAPSED_CYCLES}};
    std::vector<rdc_gpu_field_value_t> got;
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);
    // The read starts the profiler, so that dropping it calls hsa_shut_down().
    ASSERT_EQ(rdc_telemetry_fields_value_get(field, 1, collect, &got), RDC_ST_OK);
    std::atomic<bool> started{false};
    std::atomic<bool> init_done{false};
    bool done_during_drop = false;
    std::thread init;
    rdc_fake_rocp::on_hsa_shut_down([&] {
      init = std::thread([&] {
        started = true;
        EXPECT_EQ(rdc_module_init(0), RDC_ST_OK);
        init_done = true;
      });
      while (!started) std::this_thread::yield();
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      done_during_drop = init_done;
    });
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
    rdc_fake_rocp::on_hsa_shut_down({});
    ASSERT_TRUE(init.joinable());
    init.join();
    EXPECT_FALSE(done_during_drop);
    EXPECT_TRUE(init_done);
    EXPECT_EQ(rdc_fake_rocp::hsa_shut_downs(), 1u);
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
  });
}

// Handles on threads of their own that all read at once: the first read starts the profiler, only
// once, and every read gets the value of its own GPU.
TEST(Rocp, HandlesThatReadAtTheSameTimeStartTheProfilerOnce) {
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
        ++started;
        while (started < kThreads) std::this_thread::yield();  // no thread reads before all start
        for (uint32_t i = 0; i < kReads; ++i) {
          std::vector<rdc_gpu_field_value_t> got;
          if (rdc_telemetry_fields_value_get(field, 1, collect, &got) != RDC_ST_OK ||
              got.size() != 1 || got[0].field_value.status != RDC_ST_OK ||
              got[0].field_value.value.dbl != expected[gpu]) {
            ++failures;
          }
        }
        if (rdc_module_destroy() != RDC_ST_OK) ++failures;
      });
    }
    for (auto& thread : pool) thread.join();
    EXPECT_EQ(failures, 0u);
    EXPECT_EQ(rdc_fake_rocp::hsa_inits(), 1u);
    EXPECT_EQ(rdc_fake_rocp::hsa_shut_downs(), 1u);
  });
}

// Threads that each start and stop their own handle over and over, as when each thread of a
// program opens its own embedded RDC handle. Every call succeeds. With another handle reading
// the whole time, they share the profiler it started; with none, nothing is left after the last
// stop.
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

TEST(Rocp, HandlesThatStartAndStopOnManyThreadsShareTheProfilerOfAReadingHandle) {
  in_child(1, {}, [] {
    rdc_gpu_field_t field[] = {{0, RDC_FI_PROF_ELAPSED_CYCLES}};
    ASSERT_EQ(rdc_module_init(0), RDC_ST_OK);  // the reading handle
    std::atomic<uint32_t> failures{0};
    uint32_t reads = 0;
    start_and_stop_on_threads(8, 500, &failures, [&] {
      std::vector<rdc_gpu_field_value_t> got;
      EXPECT_EQ(rdc_telemetry_fields_value_get(field, 1, collect, &got), RDC_ST_OK);
      ASSERT_EQ(got.size(), 1u);
      EXPECT_EQ(got[0].field_value.status, RDC_ST_OK);
      ++reads;
    });
    EXPECT_EQ(failures, 0u);
    EXPECT_GT(reads, 0u);
    EXPECT_EQ(rdc_fake_rocp::hsa_inits(), 1u);
    EXPECT_EQ(rdc_fake_rocp::hsa_shut_downs(), 0u);
    EXPECT_EQ(rdc_module_destroy(), RDC_ST_OK);
    EXPECT_EQ(rdc_fake_rocp::hsa_shut_downs(), 1u);
  });
}

TEST(Rocp, HandlesThatStartAndStopOnManyThreadsLeaveNoProfiler) {
  in_child(1, {}, [] {
    std::atomic<uint32_t> failures{0};
    start_and_stop_on_threads(8, 2000, &failures, [] { std::this_thread::yield(); });
    EXPECT_EQ(failures, 0u);
    std::vector<uint32_t> ids(MAX_NUM_FIELDS);
    uint32_t count = 0;
    EXPECT_EQ(rdc_telemetry_fields_query(ids.data(), &count), RDC_ST_FAIL_LOAD_MODULE);
  });
}

// RdcRocpLib loads the module for a handle and destroys it when the handle stops: it gives back
// the reference that the module's init took, and none for an init that took none.
TEST(Rocp, AHandleThatStopsGivesTheModuleBackItsReference) {
  in_child(1, {}, [] {
    rdc_gpu_field_t field[] = {{0, RDC_FI_PROF_ELAPSED_CYCLES}};
    std::vector<rdc_gpu_field_value_t> got;
    {
      amd::rdc::RdcRocpLib first;
      EXPECT_EQ(first.rdc_telemetry_fields_value_get(field, 1, collect, &got), RDC_ST_OK);
      {
        setenv("RDC_DISABLE_ROCP", "1", 1);
        amd::rdc::RdcRocpLib disabled;  // its init takes no reference
        unsetenv("RDC_DISABLE_ROCP");
      }
      {
        amd::rdc::RdcRocpLib second;
        EXPECT_EQ(second.rdc_telemetry_fields_value_get(field, 1, collect, &got), RDC_ST_OK);
      }
      EXPECT_EQ(first.rdc_telemetry_fields_value_get(field, 1, collect, &got), RDC_ST_OK);
      EXPECT_EQ(rdc_fake_rocp::hsa_shut_downs(), 0u);
    }
    EXPECT_EQ(rdc_fake_rocp::hsa_inits(), 1u);
    EXPECT_EQ(rdc_fake_rocp::hsa_shut_downs(), 1u);
    EXPECT_EQ(rdc_telemetry_fields_value_get(field, 1, collect, &got), RDC_ST_FAIL_LOAD_MODULE);
    ASSERT_EQ(got.size(), 3u);
    for (const auto& value : got) EXPECT_EQ(value.field_value.status, RDC_ST_OK);
  });
}

}  // namespace
