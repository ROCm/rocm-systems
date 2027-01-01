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

// The fake profiler of rdc_rocp_test_helper: the helper's own sources with the link-time fake of
// rocprofiler-sdk and HSA (fake_rocprofiler.cc), which the ROCp module tests start in place of
// rdc_rocp_helper. The tests set the fake up through the environment, which the helper inherits:
//   RDC_FAKE_ROCP_AGENTS         its GPU agents (2)
//   RDC_FAKE_ROCP_GPU_ID_BASE    the KFD id of agent 0, then one more per agent (0x1000, the
//                                fake AMD SMI's KFD id of GPU 0)
//   RDC_FAKE_ROCP_FAIL_HSA_INIT  set: hsa_init() fails
//   RDC_FAKE_ROCP_INIT_THREAD    set: hsa_init() starts a thread that waits until the helper ends,
//                                as ROCr starts threads of its own
//   RDC_FAKE_ROCP_SAMPLE         "kill:N": the helper is killed at its N-th sample;
//                                "kill-first:N": only the first helper to start is;
//                                "hang:N": that sample never returns
//   RDC_FAKE_ROCP_LOG            a file to which the helper adds "start <pid>" when it starts,
//                                "hsa_init <pid>" when its profiler's hsa_init() succeeds, and
//                                "sample <pid> <env>" with what its profiler ran with at its
//                                first sample
#include <fcntl.h>
#include <signal.h>
#include <unistd.h>

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

#include "fake_rocprofiler.h"

namespace {

// The lines of the log that start with `kind`.
size_t logged(const std::string& kind) {
  const char* path = getenv("RDC_FAKE_ROCP_LOG");
  FILE* log = path != nullptr ? fopen(path, "r") : nullptr;
  if (log == nullptr) return 0;
  size_t count = 0;
  char line[512];
  while (fgets(line, sizeof(line), log) != nullptr) {
    if (strncmp(line, kind.c_str(), kind.size()) == 0) ++count;
  }
  fclose(log);
  return count;
}

uint64_t number(const char* name, uint64_t fallback) {
  const char* value = getenv(name);
  return value != nullptr ? strtoull(value, nullptr, 0) : fallback;
}

void log_line(const std::string& line) {
  const char* path = getenv("RDC_FAKE_ROCP_LOG");
  if (path == nullptr) return;
  const int fd = open(path, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0600);
  if (fd < 0) return;
  const std::string text = line + "\n";
  if (write(fd, text.data(), text.size()) < 0) {
    // The test that reads the log finds the line missing.
  }
  close(fd);
}

std::string env(const char* name) {
  const char* value = getenv(name);
  return std::string(name) + "=" + (value != nullptr ? value : "(unset)");
}

[[maybe_unused]] const bool configured = [] {
  rdc_fake_rocp::Config config;
  config.agents = static_cast<uint32_t>(number("RDC_FAKE_ROCP_AGENTS", config.agents));
  config.gpu_id_base = number("RDC_FAKE_ROCP_GPU_ID_BASE", config.gpu_id_base);
  if (getenv("RDC_FAKE_ROCP_FAIL_HSA_INIT") != nullptr) {
    config.failures.push_back({rdc_fake_rocp::Call::HsaInit});
  }
  rdc_fake_rocp::configure(config);
  const bool init_thread = getenv("RDC_FAKE_ROCP_INIT_THREAD") != nullptr;
  rdc_fake_rocp::on_hsa_init([init_thread] {
    log_line("hsa_init " + std::to_string(getpid()));
    if (init_thread) {
      std::thread([] {
        for (;;) pause();
      }).detach();
    }
  });

  std::string action;
  uint32_t at = 0;
  if (const char* sample = getenv("RDC_FAKE_ROCP_SAMPLE")) {
    const char* colon = strchr(sample, ':');
    if (colon != nullptr) {
      action.assign(sample, colon);
      at = static_cast<uint32_t>(strtoul(colon + 1, nullptr, 10));
    }
  }
  rdc_fake_rocp::on_sample([action, at](uint32_t, uint32_t sample) {
    if (sample == 1) {
      char cwd[PATH_MAX] = {};
      log_line("sample " + std::to_string(getpid()) + " " + env("HSA_TOOLS_LIB") + " " +
               env("ROCPROFILER_ONDEMAND_QUEUE") + " " + env("ROCPROFILER_METRICS_PATH") +
               " cwd=" + (getcwd(cwd, sizeof(cwd)) != nullptr ? cwd : "?"));
    }
    if (sample != at) return;
    if (action == "kill" || (action == "kill-first" && logged("start ") == 1)) {
      kill(getpid(), SIGKILL);
    }
    if (action == "hang") {
      for (;;) pause();
    }
  });
  log_line("start " + std::to_string(getpid()));
  return true;
}();

}  // namespace
