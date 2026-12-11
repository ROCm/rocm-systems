// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "process_list_concurrent_read.h"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <poll.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "kfd_helper_test_util.h"
#include "rocm_smi/kfd_ioctl.h"
#include "test_common.h"

namespace {

using amdsmi_test::DrmMemory;
using amdsmi_test::DrmMemoryBytes;
using amdsmi_test::FindHelperKfdPids;
using amdsmi_test::HelperReport;
using amdsmi_test::HelperStopper;
using amdsmi_test::InInitialPidNamespace;
using amdsmi_test::IsEnvironmentFailure;
using amdsmi_test::KfdVram;
using amdsmi_test::KfdVramIsInGtt;
using amdsmi_test::kIocAcquireVm;
using amdsmi_test::kIocAllocMemoryOfGpu;
using Clock = std::chrono::steady_clock;

constexpr size_t kMaxProcs = 512;
constexpr auto kPhaseBudget = std::chrono::seconds(20);
// Fewest queries each phase must finish within kPhaseBudget, so a library that
// slows to a few queries cannot pass: rounds that query every GPU in turn, and
// calls per reader in the concurrent phase. Each is that phase's smallest plan.
constexpr int kMinRounds = 5;
constexpr int kMinCallsPerReader = 20;
const uint64_t kPageSize = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));

// VRAM the helper holds on GPU `gpu`: 2 MiB steps tell the GPUs apart, and
// `tag` pages tell concurrent runs of this test apart.
uint64_t HelperVram(size_t gpu, uint32_t tag) { return (gpu + 1) * (2ULL << 20) + tag * kPageSize; }
// Of it, the helper leaves this much unmapped. KFD counts it and the helper's
// DRM client does not, so in the initial PID namespace the VRAM each list
// reports is the VRAM KFD reports for the helper on that GPU.
constexpr uint64_t kUnmappedVram = 1ULL << 20;

struct HelperGpu {
  uint32_t kfd_gpu_id;
  std::string render_node;
};

// Runs in the forked helper, system calls only: allocates HelperVram(i, tag)
// on GPU i through KFD and maps all but kUnmappedVram of it there, so that its
// DRM client on GPU i reports that part, writes {step, errno} to `fd`, then
// waits to be killed.
[[noreturn]] void RunHelper(const std::vector<HelperGpu>& gpus, uint32_t tag, pid_t parent,
                            int fd) {
  // Never outlive the test, even if it crashes. The signal follows the forking
  // thread, which is gtest's main thread.
  if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || getppid() != parent) {
    _exit(1);
  }
  HelperReport report;
  report.step = HelperReport::kReady;
  const int kfd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
  if (kfd < 0) {
    report.step = HelperReport::kOpenKfd;
  }
  for (size_t i = 0; report.step == HelperReport::kReady && i < gpus.size(); ++i) {
    const int drm = open(gpus[i].render_node.c_str(), O_RDWR | O_CLOEXEC);
    kfd_ioctl_acquire_vm_args vm{};
    vm.drm_fd = static_cast<uint32_t>(drm);
    vm.gpu_id = gpus[i].kfd_gpu_id;
    kfd_ioctl_alloc_memory_of_gpu_args mem{};
    mem.va_addr = (1ULL << 40) + (static_cast<uint64_t>(i) << 32);
    mem.size = HelperVram(i, tag) - kUnmappedVram;
    mem.gpu_id = gpus[i].kfd_gpu_id;
    mem.flags =
        static_cast<uint32_t>(KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                              KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE);
    kfd_ioctl_alloc_memory_of_gpu_args unmapped = mem;
    unmapped.va_addr = mem.va_addr + (1ULL << 31);
    unmapped.size = kUnmappedVram;
    uint32_t map_gpu_id = gpus[i].kfd_gpu_id;
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&map_gpu_id);
    map.n_devices = 1;
    if (drm < 0) {
      report.step = HelperReport::kOpenRenderNode;
    } else if (ioctl(kfd, kIocAcquireVm, &vm) != 0) {
      report.step = HelperReport::kAcquireVm;
    } else if (ioctl(kfd, kIocAllocMemoryOfGpu, &mem) != 0 ||
               ioctl(kfd, kIocAllocMemoryOfGpu, &unmapped) != 0) {
      report.step = HelperReport::kAllocVram;
    } else {
      map.handle = mem.handle;
      if (ioctl(kfd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map) != 0) {
        report.step = HelperReport::kMapVram;
      }
    }
  }
  if (report.step != HelperReport::kReady) {
    report.err = errno;
  }
  if (write(fd, &report, sizeof(report)) != sizeof(report) || report.step != HelperReport::kReady) {
    _exit(1);
  }
  for (;;) {
    pause();
  }
}

enum Outcome { kRight, kWrongMemory, kMissing, kEmpty, kError, kNumOutcomes };

// The VRAM and GTT one GPU's process list must report for the helper: what its
// DRM client there reports (the part it mapped and the GPU's page tables for
// it), and in the initial PID namespace the VRAM KFD reports for it on that GPU
// where that is larger, taken as GTT where amdgpu places KFD's VRAM in GTT. In
// a PID namespace other than the initial one, KFD's statistics are not
// available. DRM fdinfo names only a GPU's PCI device, so it cannot tell the
// partitions of a GPU apart: when any GPU is split into partitions, the sizes
// are not compared, and the larger one need only reach `at_least` (any).
struct HelperMemory {
  uint64_t vram = 0;
  uint64_t gtt = 0;
  bool any = false;
  uint64_t at_least = 0;
};

// Looks the helper up in one GPU's process list, which must report `memory`
// for it.
Outcome QueryOnce(amdsmi_processor_handle gpu, pid_t pid, const HelperMemory& memory,
                  std::vector<amdsmi_proc_info_t>* procs) {
  uint32_t count = static_cast<uint32_t>(procs->size());
  amdsmi_status_t status = amdsmi_get_gpu_process_list(gpu, &count, procs->data());
  if (status == AMDSMI_STATUS_OUT_OF_RESOURCES) {
    procs->resize(count + 64);
    count = static_cast<uint32_t>(procs->size());
    status = amdsmi_get_gpu_process_list(gpu, &count, procs->data());
  }
  if (status != AMDSMI_STATUS_SUCCESS) {
    return kError;
  }
  if (count == 0) {
    return kEmpty;
  }
  for (uint32_t i = 0; i < count && i < procs->size(); ++i) {
    const amdsmi_proc_info_t& proc = (*procs)[i];
    if (proc.pid == static_cast<uint32_t>(pid)) {
      const bool right = memory.any ? std::max(proc.memory_usage.vram_mem,
                                               proc.memory_usage.gtt_mem) >= memory.at_least
                                    : proc.memory_usage.vram_mem == memory.vram &&
                                          proc.memory_usage.gtt_mem == memory.gtt;
      return right ? kRight : kWrongMemory;
    }
  }
  return kMissing;
}

struct Tally {
  std::atomic<int> count[kNumOutcomes] = {};
  int failures() const {
    return count[kWrongMemory] + count[kMissing] + count[kEmpty] + count[kError];
  }
  int total() const { return failures() + count[kRight]; }
  std::string str() const {
    std::ostringstream ss;
    ss << count[kWrongMemory] << " with other memory sizes, " << count[kMissing]
       << " without the helper, " << count[kEmpty] << " empty, " << count[kError]
       << " failed calls, of " << total();
    return ss.str();
  }
};

}  // namespace

TestProcessListConcurrentRead::TestProcessListConcurrentRead() : TestBase() {
  set_title("AMDSMI Process List Concurrent Read Test");
  set_description(
      "This test verifies that amdsmi_get_gpu_process_list reports a process "
      "that uses every GPU with each GPU's own memory usage, both when the GPUs "
      "are queried in turn and when several threads query them at once.");
}

TestProcessListConcurrentRead::~TestProcessListConcurrentRead(void) {}

void TestProcessListConcurrentRead::SetUp(void) {
  TestBase::SetUp();
  return;
}

void TestProcessListConcurrentRead::DisplayTestInfo(void) { TestBase::DisplayTestInfo(); }

void TestProcessListConcurrentRead::DisplayResults(void) const {
  TestBase::DisplayResults();
  return;
}

void TestProcessListConcurrentRead::Close() { TestBase::Close(); }

void TestProcessListConcurrentRead::Run(void) {
  TestBase::Run();
  PRINT_VERBOSITY();
  if (setup_failed_) {
    std::cout << "** SetUp Failed for this test. Skipping.**" << std::endl;
    return;
  }

  const size_t num_gpus = num_monitor_devs();
  if (num_gpus == 0) {
    GTEST_SKIP() << "No GPUs found";
  }
  std::vector<HelperGpu> gpus;
  bool partitioned = false;
  for (size_t i = 0; i < num_gpus; ++i) {
    amdsmi_kfd_info_t kfd_info{};
    amdsmi_enumeration_info_t enum_info{};
    amdsmi_status_t status = amdsmi_get_gpu_kfd_info(processor_handles_[i], &kfd_info);
    if (status == AMDSMI_STATUS_SUCCESS) {
      status = amdsmi_get_gpu_enumeration_info(processor_handles_[i], &enum_info);
    }
    if (status == AMDSMI_STATUS_NOT_SUPPORTED) {
      GTEST_SKIP() << "GPU " << i << " has no KFD info";
    }
    ASSERT_EQ(status, AMDSMI_STATUS_SUCCESS) << "GPU " << i;
    // The library reports a KFD id of UINT64_MAX, or a render minor of 0 or
    // UINT32_MAX, when it does not know the node.
    if (kfd_info.kfd_id == std::numeric_limits<uint64_t>::max() || enum_info.drm_render == 0 ||
        enum_info.drm_render == std::numeric_limits<uint32_t>::max()) {
      GTEST_SKIP() << "GPU " << i << " has no known KFD node or render node";
    }
    // A partition past the first; 0xFFFFFFFF where partitions are not supported.
    if (kfd_info.current_partition_id != 0 &&
        kfd_info.current_partition_id != std::numeric_limits<uint32_t>::max()) {
      partitioned = true;
    }
    gpus.push_back({static_cast<uint32_t>(kfd_info.kfd_id),
                    "/dev/dri/renderD" + std::to_string(enum_info.drm_render)});
  }

  const uint32_t tag = std::random_device{}() % 255 + 1;
  int fds[2];
  ASSERT_EQ(pipe(fds), 0);
  const pid_t parent = getpid();
  const pid_t helper = fork();
  if (helper < 0) {
    close(fds[0]);
    close(fds[1]);
    FAIL() << "fork failed, errno " << errno;
  }
  if (helper == 0) {
    close(fds[0]);
    RunHelper(gpus, tag, parent, fds[1]);
  }
  close(fds[1]);
  HelperStopper stopper{helper, helper};
  HelperReport report;
  pollfd ready{fds[0], POLLIN, 0};
  if (poll(&ready, 1, 30000) == 1) {
    if (read(fds[0], &report, sizeof(report)) != sizeof(report)) {
      report.step = -1;
    }
  }
  close(fds[0]);
  if (report.step == -1) {
    FAIL() << "The helper exited or did not report within 30 s";
  }
  if (report.step != HelperReport::kReady) {
    if (IsEnvironmentFailure(report)) {
      GTEST_SKIP() << "Cannot use the GPU through KFD: step " << report.step << ", errno "
                   << report.err;
    }
    FAIL() << "Helper setup failed: step " << report.step << ", errno " << report.err;
  }
  // The helper holds HelperVram(i, tag) on every GPU i.
  const std::vector<pid_t> kfd_pids = FindHelperKfdPids(helper, [&](const std::string& pid) {
    for (size_t i = 0; i < gpus.size(); ++i) {
      if (KfdVram(pid, gpus[i].kfd_gpu_id) != HelperVram(i, tag)) {
        return false;
      }
    }
    return true;
  });
  // A second match is another run of this test that drew the same tag.
  if (kfd_pids.size() > 1) {
    GTEST_SKIP() << "Another process holds the helper's exact VRAM";
  }
  ASSERT_EQ(kfd_pids.size(), 1u) << "KFD does not report exactly the helper's VRAM";
  const pid_t kfd_pid = kfd_pids[0];
  stopper.kfd_pid = kfd_pid;
  const bool initial_pid_namespace = InInitialPidNamespace();
  std::vector<HelperMemory> memory(num_gpus);
  for (size_t i = 0; i < num_gpus; ++i) {
    if (partitioned) {
      // KFD's count for the GPU reaches its list, as VRAM or GTT.
      memory[i].any = true;
      memory[i].at_least = initial_pid_namespace ? HelperVram(i, tag) : 0;
      continue;
    }
    const DrmMemory drm = DrmMemoryBytes(helper, gpus[i].render_node);
    const bool vram_in_gtt = KfdVramIsInGtt(gpus[i].kfd_gpu_id, gpus[i].render_node);
    // The DRM client reports the part the helper mapped, as GTT where amdgpu
    // places KFD's VRAM in GTT.
    ASSERT_GE(vram_in_gtt ? drm.gtt : drm.vram, HelperVram(i, tag) - kUnmappedVram)
        << "GPU " << i << "'s fdinfo misses the helper";
    memory[i] = {drm.vram, drm.gtt};
    if (initial_pid_namespace) {
      uint64_t& size = vram_in_gtt ? memory[i].gtt : memory[i].vram;
      size = std::max(size, HelperVram(i, tag));
    }
  }

  // Lists cached before the helper started are served for up to
  // AMDSMI_PROCESS_INFO_CACHE_MS, so wait until every GPU lists it.
  const char* cache_ms = std::getenv("AMDSMI_PROCESS_INFO_CACHE_MS");
  const auto listed_by =
      Clock::now() + std::chrono::seconds(10) +
      std::chrono::milliseconds(cache_ms ? std::strtoul(cache_ms, nullptr, 10) : 0);
  std::vector<amdsmi_proc_info_t> procs(kMaxProcs);
  for (size_t i = 0; i < num_gpus; ++i) {
    Outcome outcome = QueryOnce(processor_handles_[i], helper, memory[i], &procs);
    while (outcome != kRight && Clock::now() < listed_by) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      outcome = QueryOnce(processor_handles_[i], helper, memory[i], &procs);
    }
    ASSERT_EQ(outcome, kRight) << "GPU " << i << " does not list the helper with its memory";
  }

  // Query the GPUs in turn: each list must carry that GPU's own numbers. At the
  // default cache period this mostly checks attribution; a cross-GPU mix-up of
  // cached data also shows here with AMDSMI_PROCESS_INFO_CACHE_MS=100.
  Tally in_turn;
  const int rounds = std::max(kMinRounds, 400 / static_cast<int>(num_gpus));
  const auto in_turn_end = Clock::now() + kPhaseBudget;
  int rounds_done = 0;
  for (; rounds_done < rounds && Clock::now() < in_turn_end; ++rounds_done) {
    for (size_t i = 0; i < num_gpus; ++i) {
      ++in_turn.count[QueryOnce(processor_handles_[i], helper, memory[i], &procs)];
    }
  }
  EXPECT_EQ(in_turn.failures(), 0) << "Queries in turn: " << in_turn.str();
  EXPECT_GE(rounds_done, kMinRounds) << "Rounds of queries in turn finished in the time allowed";

  // Two unsynchronized readers per GPU.
  Tally concurrent;
  const size_t num_readers = 2 * num_gpus;
  const int calls = std::max(kMinCallsPerReader, 4000 / static_cast<int>(num_readers));
  const auto concurrent_end = Clock::now() + kPhaseBudget;
  std::vector<std::thread> readers;
  for (size_t r = 0; r < num_readers; ++r) {
    readers.emplace_back([&, gpu = r % num_gpus] {
      std::vector<amdsmi_proc_info_t> list(kMaxProcs);
      for (int c = 0; c < calls && Clock::now() < concurrent_end; ++c) {
        ++concurrent.count[QueryOnce(processor_handles_[gpu], helper, memory[gpu], &list)];
      }
    });
  }
  for (auto& reader : readers) {
    reader.join();
  }
  EXPECT_EQ(concurrent.failures(), 0) << "Concurrent queries: " << concurrent.str();
  EXPECT_GE(concurrent.total(), kMinCallsPerReader * static_cast<int>(num_readers))
      << "Concurrent queries finished in the time allowed";
  IF_VERB(STANDARD) {
    std::cout << "\t**Queries in turn: " << in_turn.str()
              << "\n\t**Concurrent queries: " << concurrent.str() << std::endl;
    if (num_gpus < 2) {
      std::cout << "\t**One GPU: telling GPUs' numbers apart needs two or more" << std::endl;
    }
    if (partitioned) {
      std::cout << "\t**GPUs split into partitions: only KFD's VRAM count checked" << std::endl;
    }
  }
}
