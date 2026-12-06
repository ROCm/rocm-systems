// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "process_cache_isolation.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "test_common.h"

namespace {

// The cache window is read once, when the library loads, so a test cannot
// widen it at run time. Below this the window is shorter than the test's own
// run time, every call refreshes, and the cross-device path is never reached.
constexpr long kMinWindowMs = 1000;

}  // namespace

TestProcessCacheIsolation::TestProcessCacheIsolation() : TestBase() {
  set_title("AMDSMI Process Metric Cache Isolation Test");
  set_description(
      "This test verifies that the per-process metric cache is isolated per "
      "GPU: querying one GPU must not change what a second GPU reports for the "
      "same process while both are still inside the cache window.");
}

TestProcessCacheIsolation::~TestProcessCacheIsolation(void) {}

void TestProcessCacheIsolation::SetUp(void) {
  TestBase::SetUp();
  return;
}

void TestProcessCacheIsolation::DisplayTestInfo(void) { TestBase::DisplayTestInfo(); }

void TestProcessCacheIsolation::DisplayResults(void) const {
  TestBase::DisplayResults();
  return;
}

void TestProcessCacheIsolation::Close() { TestBase::Close(); }

void TestProcessCacheIsolation::Run(void) {
  TestBase::Run();
  PRINT_VERBOSITY();
  if (setup_failed_) {
    std::cout << "** SetUp Failed for this test. Skipping.**" << std::endl;
    return;
  }

  const char* window_env = getenv("AMDSMI_PROCESS_INFO_CACHE_MS");
  const long window_ms = (window_env != nullptr) ? strtol(window_env, nullptr, 10) : 0;
  if (window_ms < kMinWindowMs) {
    std::cout << "\t**Skipping: run with AMDSMI_PROCESS_INFO_CACHE_MS >= " << kMinWindowMs
              << " so that the cached path is exercised." << std::endl;
    return;
  }

  // Two-call (count, then fetch) read of one GPU's process list.
  auto read_list = [&](uint32_t idx, std::vector<amdsmi_proc_info_t>* out) -> amdsmi_status_t {
    uint32_t num_procs = 0;
    amdsmi_status_t err = amdsmi_get_gpu_process_list(processor_handles_[idx], &num_procs, nullptr);
    if (err != AMDSMI_STATUS_SUCCESS) {
      return err;
    }
    out->assign(num_procs, amdsmi_proc_info_t{});
    if (num_procs == 0) {
      return AMDSMI_STATUS_SUCCESS;
    }
    uint32_t count = num_procs;
    err = amdsmi_get_gpu_process_list(processor_handles_[idx], &count, out->data());
    if (err == AMDSMI_STATUS_SUCCESS) {
      out->resize(std::min(count, num_procs));
    }
    return err;
  };

  auto find_pid = [](const std::vector<amdsmi_proc_info_t>& procs, uint32_t pid,
                     amdsmi_proc_info_t* out) -> bool {
    for (const auto& proc : procs) {
      if (proc.pid == pid) {
        *out = proc;
        return true;
      }
    }
    return false;
  };

  // Discovery sweep. Every device's cache is cold here, so each one refreshes
  // and reports its own figures; this is the reference the probe compares to.
  std::map<uint32_t, std::map<uint32_t, uint64_t>> mem_by_pid;
  for (uint32_t i = 0; i < num_monitor_devs(); ++i) {
    std::vector<amdsmi_proc_info_t> procs;
    const amdsmi_status_t err = read_list(i, &procs);
    if (err == AMDSMI_STATUS_NOT_SUPPORTED) {
      std::cout << "\t**GPU process list: Not Supported" << std::endl;
      return;
    }
    if (err != AMDSMI_STATUS_SUCCESS) {
      continue;
    }
    for (const auto& proc : procs) {
      mem_by_pid[proc.pid][i] = proc.mem;
    }
  }

  // The probe needs one process listed on two GPUs with *different* memory
  // figures; if the two figures matched, a leaked value would be
  // indistinguishable from a correct one and the test would prove nothing.
  uint32_t pid = 0;
  uint32_t gpu_a = 0;
  uint32_t gpu_b = 0;
  for (const auto& entry : mem_by_pid) {
    const auto& per_gpu = entry.second;
    if (per_gpu.size() < 2) {
      continue;
    }
    for (auto first = per_gpu.begin(); first != per_gpu.end() && pid == 0; ++first) {
      for (auto second = std::next(first); second != per_gpu.end(); ++second) {
        if (first->second != second->second) {
          pid = entry.first;
          gpu_a = first->first;
          gpu_b = second->first;
          break;
        }
      }
    }
    if (pid != 0) {
      break;
    }
  }

  if (pid == 0) {
    std::cout << "\t**Skipping: needs a process on two GPUs with different per-GPU memory "
                 "figures (for example a workload allocating different amounts on two GPUs)."
              << std::endl;
    return;
  }

  const uint64_t mem_a = mem_by_pid[pid][gpu_a];
  const uint64_t mem_b = mem_by_pid[pid][gpu_b];
  IF_VERB(STANDARD) {
    std::cout << "\t**Probing pid " << std::dec << pid << ": GPU " << gpu_a << " reports " << mem_a
              << " B, GPU " << gpu_b << " reports " << mem_b << " B" << std::endl;
  }

  // Each read happens inside the cache window, so none of them refreshes. With
  // a cache shared between devices, the second device in each sequence reads
  // back the first device's entry and reports its memory figure.
  auto probe = [&](uint32_t gpu, uint64_t expected, const std::string& step) {
    std::vector<amdsmi_proc_info_t> procs;
    const amdsmi_status_t err = read_list(gpu, &procs);
    DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, err, AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(err, AMDSMI_STATUS_SUCCESS);
    if (err != AMDSMI_STATUS_SUCCESS) {
      return;
    }
    amdsmi_proc_info_t info{};
    EXPECT_TRUE(find_pid(procs, pid, &info))
        << "pid " << pid << " disappeared from GPU " << gpu << " at " << step;
    EXPECT_EQ(info.mem, expected)
        << "GPU " << gpu << " reported " << info.mem << " B for pid " << pid << " at " << step
        << ", expected " << expected << " B. A cache shared between devices makes a GPU report "
        << "another GPU's per-process metrics.";
  };

  probe(gpu_a, mem_a, "A->B->A step 1");
  probe(gpu_b, mem_b, "A->B->A step 2");
  probe(gpu_a, mem_a, "A->B->A step 3");

  probe(gpu_b, mem_b, "B->A->B step 1");
  probe(gpu_a, mem_a, "B->A->B step 2");
  probe(gpu_b, mem_b, "B->A->B step 3");
}
