// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Reads processes from a mock /proc and a mock KFD process root, so the
// fdinfo-based numbers are checked without a GPU or another process.

#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/inotify.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <future>
#include <limits>
#include <map>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "amd_smi/impl/amd_smi_kfd_process_list.h"
#include "amd_smi/impl/amd_smi_test_overrides.h"
#include "amd_smi/impl/fdinfo.h"
#include "rocm_smi/rocm_smi_device.h"
#include "rocm_smi/rocm_smi_kfd.h"
#include "rocm_smi/rocm_smi_main.h"
#include "test_fixture_utils.h"
#include "test_seccomp_utils.h"

namespace {

using amd::smi::AMDSmiDrm;
using amd::smi::AMDSmiGPUDevice;
using amd::smi::testing::ScopedOverride;
using amd::smi::testing::ScopedProcessorRegistration;

// An address no real GPU is likely to have, and the same address as fdinfo
// prints it.
constexpr char kBdfText[] = "0000:fe:1f.7";
constexpr char kOtherBdfText[] = "0000:c3:00.0";
constexpr uint64_t kKfdGpuId = 41651;
constexpr uint64_t kOtherKfdGpuId = 1234;
constexpr uint64_t kUnrelatedKfdGpuId = 5678;

amdsmi_bdf_t TestBdf() {
  amdsmi_bdf_t bdf{};
  bdf.bus_number = 0xfe;
  bdf.device_number = 0x1f;
  bdf.function_number = 7;
  return bdf;
}

amdsmi_bdf_t OtherTestBdf() {
  amdsmi_bdf_t bdf{};
  bdf.bus_number = 0xc3;
  return bdf;
}

// Points rocm_smi's KFD process root and /proc at mock trees for one test. The
// mock /proc names the initial PID namespace, by whose PIDs the mock KFD tree's
// directories are named, as on a host.
class ScopedRocmSmiProcRoots {
 public:
  ScopedRocmSmiProcRoots(FakeSysfsTree* proc, const std::string& kfd_root)
      : proc_root_(proc->root()), kfd_root_(kfd_root) {
    std::filesystem::create_directories(proc_root_ + "/self/ns");
    // PROC_PID_INIT_INO in the kernel's include/linux/proc_ns.h.
    std::filesystem::create_symlink("pid:[4026531836]", proc_root_ + "/self/ns/pid");
    amd::smi::SetProcPathRootForTesting(proc_root_.c_str());
    amd::smi::SetKFDProcPathRootForTesting(kfd_root_.c_str());
  }
  ~ScopedRocmSmiProcRoots() {
    amd::smi::SetKFDProcPathRootForTesting(nullptr);
    amd::smi::SetProcPathRootForTesting(nullptr);
  }

  ScopedRocmSmiProcRoots(const ScopedRocmSmiProcRoots&) = delete;
  ScopedRocmSmiProcRoots& operator=(const ScopedRocmSmiProcRoots&) = delete;

 private:
  std::string proc_root_;
  std::string kfd_root_;
};

// Writes /proc/<pid> for a process with one amdgpu DRM client on the GPU at
// pdev: 1 MiB of VRAM, 2 MiB of GTT, 3 KiB of CPU memory.
void AddProcess(FakeSysfsTree* proc, uint32_t pid, const std::string& pdev) {
  const std::string dir = std::to_string(pid);
  proc->WriteFile(dir + "/fdinfo/3",
                  "pos:\t0\nflags:\t02100002\ndrm-driver:\tamdgpu\ndrm-client-id:\t7\n"
                  "drm-pdev:\t" +
                      pdev +
                      "\ndrm-memory-vram:\t1024 KiB\ndrm-memory-gtt:\t2 MiB\n"
                      "drm-memory-cpu:\t3 KiB\ndrm-engine-gfx:\t5000 ns\ndrm-engine-enc:\t60 ns\n");
  proc->WriteFile(dir + "/cgroup", "0::/user.slice\n");
  std::filesystem::create_symlink("/usr/bin/fake_gpu_app", proc->root() + "/" + dir + "/exe");
}

constexpr uint64_t kVram = 1024 * 1024;
constexpr uint64_t kGtt = 2 * 1024 * 1024;
constexpr uint64_t kCpu = 3 * 1024;

// Writes the per-GPU files that KFD creates in a process's directory for every
// GPU when the process opens /dev/kfd, used or not: here for this GPU and
// another one.
void AddKfdFilesForEveryGpu(FakeSysfsTree* kfd, const std::string& pid) {
  for (const uint64_t gpu_id : {kKfdGpuId, kOtherKfdGpuId}) {
    const std::string id = std::to_string(gpu_id);
    kfd->WriteFile(pid + "/vram_" + id, "0\n");
    kfd->WriteFile(pid + "/sdma_" + id, "0\n");
    kfd->WriteFile(pid + "/stats_" + id + "/cu_occupancy", "0\n");
    kfd->WriteFile(pid + "/stats_" + id + "/evicted_ms", "0\n");
  }
}

// A GPU for the process lists: the rocm_smi device at sysfs/<card>, which has
// the address `bdf` and, as discovery sets it on a real GPU, the KFD id
// `kfd_gpu_id`; by default this test GPU's.
class TestGpu {
 public:
  explicit TestGpu(const std::string& card = "card9", const amdsmi_bdf_t& bdf = TestBdf(),
                   uint64_t kfd_gpu_id = kKfdGpuId)
      : rocm_device_(sysfs_.root() + "/" + card),
        gpu_device_(rocm_device_.index(), card, bdf, drm_),
        registration_(&gpu_device_),
        card_(card) {
    amd::smi::RocmSMI::getInstance().devices()[rocm_device_.index()]->set_kfd_gpu_id(kfd_gpu_id);
  }
  uint32_t index() const { return rocm_device_.index(); }
  amdsmi_processor_handle handle() const { return registration_.handle(); }
  // Writes `content` to the file at `path` in the GPU's sysfs directory.
  void WriteSysfsFile(const std::string& path, const std::string& content) {
    sysfs_.WriteFile(card_ + "/" + path, content);
  }
  // The file at `path` in the GPU's sysfs directory.
  std::string SysfsPath(const std::string& path) const {
    return sysfs_.root() + "/" + card_ + "/" + path;
  }

 private:
  FakeSysfsTree sysfs_;
  ScopedRocmSmiDevice rocm_device_;
  AMDSmiDrm drm_;
  AMDSmiGPUDevice gpu_device_;
  ScopedProcessorRegistration registration_;
  std::string card_;
};

// A mock /proc, KFD process root and KFD topology (no nodes unless a test adds
// them), so that no list reads the host's. The amd_smi and rocm_smi layers each
// read /proc through their own hook; both are set to the mock.
class MockProcessRoots {
 public:
  MockProcessRoots()
      : proc_root_(amd::smi::test_hooks::ProcRoot, amd::smi::test_hooks::SetProcRoot, proc_.root()),
        rocm_smi_roots_(&proc_, kfd_.root()),
        topology_root_(amd::smi::test_hooks::KfdNodesPathRoot,
                       amd::smi::test_hooks::SetKfdNodesPathRoot, topology_.root()) {}

  FakeSysfsTree& proc() { return proc_; }
  FakeSysfsTree& kfd() { return kfd_; }
  FakeSysfsTree& topology() { return topology_; }

 private:
  FakeSysfsTree proc_;
  FakeSysfsTree kfd_;
  FakeSysfsTree topology_;
  ScopedOverride<std::string> proc_root_;
  ScopedRocmSmiProcRoots rocm_smi_roots_;
  ScopedOverride<std::string> topology_root_;
};

TEST(GpuUnit, ProcessInfoSumsTheFdinfoOfAMockProcess) {
  MockProcessRoots roots;
  constexpr uint32_t kPid = 4242;
  AddProcess(&roots.proc(), kPid, kBdfText);
  // A VRAM size unlike fdinfo's, so the test shows which one is reported.
  roots.kfd().WriteFile("4242/vram_" + std::to_string(kKfdGpuId), "7\n");

  amdsmi_proc_info_t info{};
  ASSERT_EQ(gpuvsmi_get_pid_info(TestBdf(), kPid, info, kKfdGpuId), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(info.pid, kPid);
  EXPECT_STREQ(info.name, "/usr/bin/fake_gpu_app");
  EXPECT_EQ(info.memory_usage.vram_mem, kVram);
  EXPECT_EQ(info.memory_usage.gtt_mem, kGtt);
  EXPECT_EQ(info.memory_usage.cpu_mem, kCpu);
  EXPECT_EQ(info.mem, kVram + kGtt + kCpu);
  EXPECT_EQ(info.engine_usage.gfx, 5000U);
  EXPECT_EQ(info.engine_usage.enc, 60U);
}

TEST(GpuUnit, ProcessInfoFindsTheGpuInFdinfoWhenKfdDoesNotListIt) {
  MockProcessRoots roots;
  constexpr uint32_t kPid = 4243;
  AddProcess(&roots.proc(), kPid, kBdfText);
  roots.kfd().WriteFile("4243/vram_" + std::to_string(kOtherKfdGpuId), "4096\n");

  amdsmi_proc_info_t info{};
  ASSERT_EQ(gpuvsmi_get_pid_info(TestBdf(), kPid, info, kKfdGpuId), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(info.memory_usage.vram_mem, kVram);
}

TEST(GpuUnit, ProcessInfoOfAProcessOnAnotherGpuIsNotFound) {
  MockProcessRoots roots;
  constexpr uint32_t kPid = 4244;
  AddProcess(&roots.proc(), kPid, kOtherBdfText);
  roots.kfd().WriteFile("4244/vram_" + std::to_string(kOtherKfdGpuId), "4096\n");

  amdsmi_proc_info_t info{};
  EXPECT_EQ(gpuvsmi_get_pid_info(TestBdf(), kPid, info, kKfdGpuId), AMDSMI_STATUS_NOT_FOUND);
}

TEST(GpuUnit, ProcessListPlacesAProcessWhoseKfdGpusCannotBeRead) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // No process's KFD queue names a readable GPU, and each has the KFD files of
  // both GPUs. The first one's fdinfo shows this GPU, the second one's another
  // GPU; the third has no /proc entry (it exited), and the fourth shows another
  // GPU and has an fdinfo entry whose fd was closed during the read.
  constexpr uint32_t kOnThisGpu = 4250;
  constexpr uint32_t kOnAnotherGpu = 4251;
  constexpr uint32_t kWithoutProcEntry = 4256;
  constexpr uint32_t kWithClosedFd = 4257;
  for (const uint32_t pid : {kOnThisGpu, kOnAnotherGpu, kWithoutProcEntry, kWithClosedFd}) {
    roots.kfd().WriteFile(std::to_string(pid) + "/queues/0/gpuid", "not-a-gpu-id\n");
    AddKfdFilesForEveryGpu(&roots.kfd(), std::to_string(pid));
  }
  AddProcess(&roots.proc(), kOnThisGpu, kBdfText);
  AddProcess(&roots.proc(), kOnAnotherGpu, kOtherBdfText);
  AddProcess(&roots.proc(), kWithClosedFd, kOtherBdfText);
  const std::string closed_fd = roots.proc().root() + "/" + std::to_string(kWithClosedFd);
  std::filesystem::create_symlink(closed_fd + "/fdinfo/gone", closed_fd + "/fdinfo/8");

  TestGpu gpu;
  WaitOutProcessListCache();
  uint32_t num_processes = 4;
  amdsmi_proc_info_t list[4] = {};
  ASSERT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(num_processes, 1U);
  EXPECT_EQ(list[0].pid, kOnThisGpu);
  EXPECT_EQ(list[0].memory_usage.vram_mem, kVram);
  EXPECT_EQ(list[0].mem, kVram + kGtt + kCpu);
  // Its KFD statistics are not available.
  EXPECT_EQ(list[0].cu_occupancy, std::numeric_limits<decltype(list[0].cu_occupancy)>::max());
  EXPECT_EQ(list[0].evicted_time, std::numeric_limits<decltype(list[0].evicted_time)>::max());
  EXPECT_EQ(list[0].sdma_usage, std::numeric_limits<decltype(list[0].sdma_usage)>::max());
}

TEST(GpuUnit, ProcessListFailsForARunningProcessThatCannotBePlaced) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // KFD cannot say which GPU this running process uses, and its fdinfo cannot be
  // read either: a file stands where the directory should be.
  roots.kfd().WriteFile("4252/queues/0/gpuid", "not-a-gpu-id\n");
  AddKfdFilesForEveryGpu(&roots.kfd(), "4252");
  roots.proc().WriteFile("4252/fdinfo", "not a directory\n");

  TestGpu gpu;
  WaitOutProcessListCache();
  // The error from reading its GPUs (a queue GPU id that is not a number), not
  // a list without it.
  uint32_t num_processes = 4;
  amdsmi_proc_info_t list[4] = {};
  EXPECT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list),
            AMDSMI_STATUS_UNEXPECTED_DATA);
  // With no GPU's list read, the by-PID list returns it too.
  amdsmi_processor_handle handle = gpu.handle();
  uint32_t num_pids = 4;
  amdsmi_proc_info_by_pid_t by_pid[4] = {};
  EXPECT_EQ(amdsmi_get_gpu_process_list_by_pid(&handle, 1, by_pid, &num_pids),
            AMDSMI_STATUS_UNEXPECTED_DATA);
}

TEST(GpuUnit, ProcessListVramIsTheLargerCountAndMemTheSum) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // KFD places the processes on this GPU through a queue. For the first it
  // reports less VRAM than its fdinfo does (7 bytes), for the second more (it
  // also counts allocations its DRM client has not mapped), for the third the
  // largest size it reports (all-ones reads as unknown), so that mem would wrap.
  constexpr uint32_t kFdinfoMore = 4253;
  constexpr uint32_t kKfdMore = 4254;
  constexpr uint32_t kKfdLargest = 4255;
  constexpr uint64_t kKfdVram = 8 * 1024 * 1024;
  constexpr uint64_t kLargestVram = std::numeric_limits<uint64_t>::max() - 1;
  for (const auto& [pid, kfd_vram] : {std::pair<uint32_t, uint64_t>{kFdinfoMore, 7},
                                      std::pair<uint32_t, uint64_t>{kKfdMore, kKfdVram},
                                      std::pair<uint32_t, uint64_t>{kKfdLargest, kLargestVram}}) {
    const std::string dir = std::to_string(pid);
    roots.kfd().WriteFile(dir + "/queues/0/gpuid", std::to_string(kKfdGpuId) + "\n");
    AddKfdFilesForEveryGpu(&roots.kfd(), dir);
    roots.kfd().WriteFile(dir + "/vram_" + std::to_string(kKfdGpuId), std::to_string(kfd_vram));
    AddProcess(&roots.proc(), pid, kBdfText);
  }

  // KFD's node offers as much memory as the GPU has VRAM, as on a discrete GPU.
  roots.topology().WriteFile("0/mem_banks/0/properties", "heap_type 1\nsize_in_bytes 536870912\n");
  TestGpu gpu;
  gpu.WriteSysfsFile("device/mem_info_vram_total", "536870912\n");
  ScopedKfdNode kfd_node(kKfdGpuId, gpu.index());
  WaitOutProcessListCache();
  uint32_t num_processes = 4;
  amdsmi_proc_info_t list[4] = {};
  ASSERT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(num_processes, 3U);
  std::vector<uint32_t> pids{list[0].pid, list[1].pid, list[2].pid};
  std::sort(pids.begin(), pids.end());
  EXPECT_EQ(pids, (std::vector<uint32_t>{kFdinfoMore, kKfdMore, kKfdLargest}));
  for (const amdsmi_proc_info_t& proc : {list[0], list[1], list[2]}) {
    const uint64_t vram = proc.pid == kKfdLargest ? kLargestVram
                          : proc.pid == kKfdMore  ? kKfdVram
                                                  : kVram;
    EXPECT_EQ(proc.memory_usage.vram_mem, vram) << "pid " << proc.pid;
    EXPECT_EQ(proc.memory_usage.gtt_mem, kGtt) << "pid " << proc.pid;
    // A sum that does not fit stops one below all-ones.
    const uint64_t mem = proc.pid == kKfdLargest ? kLargestVram : vram + kGtt + kCpu;
    EXPECT_EQ(proc.mem, mem) << "pid " << proc.pid;
  }
}

TEST(GpuUnit, ProcessListTakesKfdVramAsGttWhereAmdgpuPlacesItInGtt) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // As on an APU with less VRAM than GTT, KFD offers more local memory than the
  // GPU has VRAM, and amdgpu places what KFD allocates as VRAM in GTT. KFD
  // reports more of it for the first process than its fdinfo's GTT, less for the
  // second.
  constexpr uint32_t kKfdMore = 4262;
  constexpr uint32_t kFdinfoMore = 4263;
  constexpr uint64_t kKfdVram = 8 * 1024 * 1024;
  for (const auto& [pid, kfd_vram] : {std::pair<uint32_t, uint64_t>{kKfdMore, kKfdVram},
                                      std::pair<uint32_t, uint64_t>{kFdinfoMore, 7}}) {
    const std::string dir = std::to_string(pid);
    roots.kfd().WriteFile(dir + "/queues/0/gpuid", std::to_string(kKfdGpuId) + "\n");
    AddKfdFilesForEveryGpu(&roots.kfd(), dir);
    roots.kfd().WriteFile(dir + "/vram_" + std::to_string(kKfdGpuId), std::to_string(kfd_vram));
    AddProcess(&roots.proc(), pid, kBdfText);
  }
  roots.topology().WriteFile("0/mem_banks/0/properties",
                             "heap_type 1\nsize_in_bytes 14040223744\n");

  TestGpu gpu;
  gpu.WriteSysfsFile("device/mem_info_vram_total", "536870912\n");
  ScopedKfdNode kfd_node(kKfdGpuId, gpu.index());
  WaitOutProcessListCache();
  uint32_t num_processes = 4;
  amdsmi_proc_info_t list[4] = {};
  ASSERT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(num_processes, 2U);
  for (const amdsmi_proc_info_t& proc : {list[0], list[1]}) {
    ASSERT_TRUE(proc.pid == kKfdMore || proc.pid == kFdinfoMore) << "pid " << proc.pid;
    const uint64_t gtt = proc.pid == kKfdMore ? kKfdVram : kGtt;
    EXPECT_EQ(proc.memory_usage.vram_mem, kVram) << "pid " << proc.pid;
    EXPECT_EQ(proc.memory_usage.gtt_mem, gtt) << "pid " << proc.pid;
    EXPECT_EQ(proc.mem, kVram + gtt + kCpu) << "pid " << proc.pid;
  }
}

TEST(GpuUnit, ProcessListKeepsKfdVramAsVramWhenTheVramTotalIsNotANumber) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // KFD's node offers more memory than an APU's VRAM would be, but the GPU's
  // VRAM total is not a number, which rocm_smi throws on: the list still
  // succeeds, with KFD's count as VRAM.
  constexpr uint32_t kPid = 4265;
  constexpr uint64_t kKfdVram = 8 * 1024 * 1024;
  const std::string dir = std::to_string(kPid);
  roots.kfd().WriteFile(dir + "/queues/0/gpuid", std::to_string(kKfdGpuId) + "\n");
  AddKfdFilesForEveryGpu(&roots.kfd(), dir);
  roots.kfd().WriteFile(dir + "/vram_" + std::to_string(kKfdGpuId), std::to_string(kKfdVram));
  AddProcess(&roots.proc(), kPid, kBdfText);
  roots.topology().WriteFile("0/mem_banks/0/properties",
                             "heap_type 1\nsize_in_bytes 14040223744\n");

  TestGpu gpu;
  gpu.WriteSysfsFile("device/mem_info_vram_total", "x\n");
  ScopedKfdNode kfd_node(kKfdGpuId, gpu.index());
  WaitOutProcessListCache();
  uint32_t num_processes = 4;
  amdsmi_proc_info_t list[4] = {};
  ASSERT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(num_processes, 1U);
  EXPECT_EQ(list[0].memory_usage.vram_mem, kKfdVram);
  EXPECT_EQ(list[0].memory_usage.gtt_mem, kGtt);
}

TEST(GpuUnit, ProcessListTakesKfdVramAsGttWhereTheGpuHasNoVramTotal) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // As on an MI300A in native mode: amdgpu manages no VRAM, so the GPU has no
  // VRAM total, and it places what KFD allocates as VRAM in GTT.
  constexpr uint32_t kPid = 4275;
  constexpr uint64_t kKfdVram = 8 * 1024 * 1024;
  const std::string dir = std::to_string(kPid);
  roots.kfd().WriteFile(dir + "/queues/0/gpuid", std::to_string(kKfdGpuId) + "\n");
  AddKfdFilesForEveryGpu(&roots.kfd(), dir);
  roots.kfd().WriteFile(dir + "/vram_" + std::to_string(kKfdGpuId), std::to_string(kKfdVram));
  AddProcess(&roots.proc(), kPid, kBdfText);
  roots.topology().WriteFile("0/mem_banks/0/properties",
                             "heap_type 1\nsize_in_bytes 14040223744\n");

  TestGpu gpu;
  amd::smi::RocmSMI::getInstance().devices()[gpu.index()]->set_bdfid((0xfeULL << 8) |
                                                                     (0x1fULL << 3) | 7);
  ScopedKfdNode kfd_node(kKfdGpuId, gpu.index());
  WaitOutProcessListCache();
  uint32_t num_processes = 4;
  amdsmi_proc_info_t list[4] = {};
  ASSERT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(num_processes, 1U);
  EXPECT_EQ(list[0].memory_usage.vram_mem, kVram);
  EXPECT_EQ(list[0].memory_usage.gtt_mem, kKfdVram);
  EXPECT_EQ(list[0].mem, kVram + kKfdVram + kCpu);
}

TEST(GpuUnit, ProcessListTakesKfdVramAsGttOnEveryPartitionOfSuchAnApu) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // As on an APU in native mode split into partitions: only the first
  // partition's render node has the GPU's VRAM total, 0, and KFD offers each
  // partition more. KFD places the process on the second partition.
  constexpr uint32_t kPid = 4264;
  constexpr uint64_t kKfdVram = 8 * 1024 * 1024;
  const std::string dir = std::to_string(kPid);
  roots.kfd().WriteFile(dir + "/queues/0/gpuid", std::to_string(kKfdGpuId) + "\n");
  AddKfdFilesForEveryGpu(&roots.kfd(), dir);
  roots.kfd().WriteFile(dir + "/vram_" + std::to_string(kKfdGpuId), std::to_string(kKfdVram));
  AddProcess(&roots.proc(), kPid, kBdfText);
  roots.topology().WriteFile("0/mem_banks/0/properties",
                             "heap_type 1\nsize_in_bytes 14040223744\n");

  // rocm_smi's address of a partition holds its ID in bits 31:28 or, with some
  // drivers, in the PCI function.
  constexpr uint64_t kBdfid = (0xfeULL << 8) | (0x1fULL << 3);
  for (const uint64_t second_bdfid : {kBdfid | (uint64_t{1} << 28), kBdfid | uint64_t{1}}) {
    // Another GPU, listed before them, with more VRAM than KFD offers: only the
    // first partition's total may count.
    TestGpu other("card8", OtherTestBdf(), kUnrelatedKfdGpuId);
    other.WriteSysfsFile("device/mem_info_vram_total", "68719476736\n");
    TestGpu first("card9", TestBdf(), kOtherKfdGpuId);
    first.WriteSysfsFile("device/mem_info_vram_total", "0\n");
    TestGpu second("card10", TestBdf(), kKfdGpuId);
    auto& devices = amd::smi::RocmSMI::getInstance().devices();
    devices[other.index()]->set_bdfid(0xc300);
    devices[first.index()]->set_bdfid(kBdfid);
    devices[second.index()]->set_bdfid(second_bdfid);
    ScopedKfdNode kfd_node(kKfdGpuId, second.index());
    WaitOutProcessListCache();
    uint32_t num_processes = 4;
    amdsmi_proc_info_t list[4] = {};
    ASSERT_EQ(amdsmi_get_gpu_process_list(second.handle(), &num_processes, list),
              AMDSMI_STATUS_SUCCESS);
    ASSERT_EQ(num_processes, 1U);
    EXPECT_EQ(list[0].pid, kPid);
    EXPECT_EQ(list[0].memory_usage.vram_mem, kVram) << "address " << std::hex << second_bdfid;
    EXPECT_EQ(list[0].memory_usage.gtt_mem, kKfdVram) << "address " << std::hex << second_bdfid;
    EXPECT_EQ(list[0].mem, kVram + kKfdVram + kCpu) << "address " << std::hex << second_bdfid;
  }
}

TEST(GpuUnit, ProcessListFailsWhenAnFdinfoFileCannotBeRead) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // KFD cannot say which GPU this running process uses. Its readable fdinfo
  // file shows another GPU, but one that cannot be read (a symlink loop) might
  // have shown this one.
  roots.kfd().WriteFile("4258/queues/0/gpuid", "not-a-gpu-id\n");
  AddKfdFilesForEveryGpu(&roots.kfd(), "4258");
  AddProcess(&roots.proc(), 4258, kOtherBdfText);
  std::filesystem::create_symlink("9", roots.proc().root() + "/4258/fdinfo/9");

  TestGpu gpu;
  WaitOutProcessListCache();
  uint32_t num_processes = 4;
  amdsmi_proc_info_t list[4] = {};
  EXPECT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list),
            AMDSMI_STATUS_UNEXPECTED_DATA);
}

TEST(GpuUnit, ProcessListFailsWhenReadingAnFdinfoFileFails) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // As in ProcessListFailsWhenAnFdinfoFileCannotBeRead, except that the file
  // that might have shown this GPU opens and then fails to read (a directory).
  roots.kfd().WriteFile("4264/queues/0/gpuid", "not-a-gpu-id\n");
  AddKfdFilesForEveryGpu(&roots.kfd(), "4264");
  AddProcess(&roots.proc(), 4264, kOtherBdfText);
  std::filesystem::create_directory(roots.proc().root() + "/4264/fdinfo/9");

  TestGpu gpu;
  WaitOutProcessListCache();
  uint32_t num_processes = 4;
  amdsmi_proc_info_t list[4] = {};
  EXPECT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list),
            AMDSMI_STATUS_UNEXPECTED_DATA);
}

TEST(GpuUnit, ProcessListFailsWhenAnFdinfoFileOfAProcessOnTheGpuCannotBeRead) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // KFD places the process on this GPU through a queue. One of its fdinfo files
  // shows this GPU; another opens and then fails to read (a directory), so its
  // usage would be missing from the sizes.
  roots.kfd().WriteFile("4265/queues/0/gpuid", std::to_string(kKfdGpuId) + "\n");
  AddKfdFilesForEveryGpu(&roots.kfd(), "4265");
  AddProcess(&roots.proc(), 4265, kBdfText);
  std::filesystem::create_directory(roots.proc().root() + "/4265/fdinfo/9");

  TestGpu gpu;
  ScopedKfdNode kfd_node(kKfdGpuId, gpu.index());
  WaitOutProcessListCache();
  uint32_t num_processes = 4;
  amdsmi_proc_info_t list[4] = {};
  EXPECT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list),
            AMDSMI_STATUS_FILE_ERROR);
}

TEST(GpuUnit, ProcessListFailsWhenTheFdinfoOfAProcessOnTheGpuCannotBeOpened) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // KFD places the process on this GPU through a queue, and its fdinfo directory
  // cannot be opened (a file stands in its place), as with EMFILE when no fd is
  // left: its sizes would read as 0.
  roots.kfd().WriteFile("4268/queues/0/gpuid", std::to_string(kKfdGpuId) + "\n");
  AddKfdFilesForEveryGpu(&roots.kfd(), "4268");
  roots.proc().WriteFile("4268/fdinfo", "not a directory\n");

  TestGpu gpu;
  ScopedKfdNode kfd_node(kKfdGpuId, gpu.index());
  WaitOutProcessListCache();
  uint32_t num_processes = 4;
  amdsmi_proc_info_t list[4] = {};
  EXPECT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list),
            AMDSMI_STATUS_DIRECTORY_NOT_FOUND);
}

TEST(GpuUnit, ProcessListFailsWhenTheFdinfoOfAProcessWithoutKfdFilesForTheGpuCannotBeOpened) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // KFD places the process on this GPU through a queue but has its per-GPU files
  // only for another GPU, so its fdinfo is searched for this GPU, and that
  // directory cannot be opened (a file stands in its place).
  roots.kfd().WriteFile("4272/queues/0/gpuid", std::to_string(kKfdGpuId) + "\n");
  roots.kfd().WriteFile("4272/vram_" + std::to_string(kOtherKfdGpuId), "0\n");
  roots.proc().WriteFile("4272/fdinfo", "not a directory\n");

  TestGpu gpu;
  ScopedKfdNode kfd_node(kKfdGpuId, gpu.index());
  WaitOutProcessListCache();
  uint32_t num_processes = 4;
  amdsmi_proc_info_t list[4] = {};
  EXPECT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list),
            AMDSMI_STATUS_DIRECTORY_NOT_FOUND);
}

TEST(GpuUnit, ProcessListFailsWhenAnFdinfoFileOfAProcessWithoutKfdFilesForTheGpuFailsToRead) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // As in ProcessListFailsWhenTheFdinfoOfAProcessWithoutKfdFilesForTheGpuCannotBeOpened,
  // except that the directory opens: its readable file shows another GPU, and one
  // that opens and then fails to read (a directory) might have shown this one.
  roots.kfd().WriteFile("4274/queues/0/gpuid", std::to_string(kKfdGpuId) + "\n");
  roots.kfd().WriteFile("4274/vram_" + std::to_string(kOtherKfdGpuId), "0\n");
  AddProcess(&roots.proc(), 4274, kOtherBdfText);
  std::filesystem::create_directory(roots.proc().root() + "/4274/fdinfo/9");

  TestGpu gpu;
  ScopedKfdNode kfd_node(kKfdGpuId, gpu.index());
  WaitOutProcessListCache();
  uint32_t num_processes = 4;
  amdsmi_proc_info_t list[4] = {};
  EXPECT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list),
            AMDSMI_STATUS_FILE_ERROR);
}

TEST(GpuUnit, ProcessListGivesOnlyKfdsCountWhenTheCallerMayNotReadAnFdinfoFile) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // KFD places the process on this GPU through a queue. The caller may read one
  // of its fdinfo files but not another, as for a process it may not trace: the
  // sizes summed from the readable one are not the process's usage, so only
  // KFD's VRAM count is listed.
  constexpr uint64_t kKfdVram = 8 * 1024 * 1024;
  roots.kfd().WriteFile("4273/queues/0/gpuid", std::to_string(kKfdGpuId) + "\n");
  AddKfdFilesForEveryGpu(&roots.kfd(), "4273");
  roots.kfd().WriteFile("4273/vram_" + std::to_string(kKfdGpuId), std::to_string(kKfdVram));
  AddProcess(&roots.proc(), 4273, kBdfText);
  roots.proc().WriteFile("4273/fdinfo/9", "drm-pdev:\t" + std::string(kBdfText) + "\n");
  std::filesystem::permissions(roots.proc().root() + "/4273/fdinfo/9",
                               std::filesystem::perms::none);

  TestGpu gpu;
  ScopedKfdNode kfd_node(kKfdGpuId, gpu.index());
  WaitOutProcessListCache();
  // Root reads files whatever their mode, so the list is read as another user.
  auto list_process = [&] {
    uint32_t num_processes = 4;
    amdsmi_proc_info_t list[4] = {};
    EXPECT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(num_processes, 1U);
    EXPECT_EQ(list[0].pid, 4273U);
    EXPECT_EQ(list[0].memory_usage.vram_mem, kKfdVram);
    EXPECT_EQ(list[0].memory_usage.gtt_mem, 0U);
    EXPECT_EQ(list[0].memory_usage.cpu_mem, 0U);
    return AMDSMI_STATUS_SUCCESS;
  };
  const amdsmi_status_t status = amd::smi::testing::RunAsUnprivilegedUser(list_process);
  std::filesystem::permissions(roots.proc().root() + "/4273/fdinfo/9",
                               std::filesystem::perms::owner_all);
  EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS);
}

TEST(GpuUnit, ProcessListKeepsAProcessOnTheGpuThatItsFdinfoDoesNotShow) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // KFD places the process on this GPU through a queue, but has its per-GPU
  // files only for another GPU, and its fdinfo shows only that GPU: the fdinfo
  // read finds nothing for this GPU, which leaves the process listed with KFD's
  // information, not the list failed.
  roots.kfd().WriteFile("4269/queues/0/gpuid", std::to_string(kKfdGpuId) + "\n");
  roots.kfd().WriteFile("4269/vram_" + std::to_string(kOtherKfdGpuId), "0\n");
  AddProcess(&roots.proc(), 4269, kOtherBdfText);

  TestGpu gpu;
  ScopedKfdNode kfd_node(kKfdGpuId, gpu.index());
  WaitOutProcessListCache();
  uint32_t num_processes = 4;
  amdsmi_proc_info_t list[4] = {};
  ASSERT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(num_processes, 1U);
  EXPECT_EQ(list[0].pid, 4269U);
}

TEST(GpuUnit, ProcessListFailsWhenAnFdinfoFileOfAProcessPlacedByFdinfoCannotBeRead) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // As in ProcessListFailsWhenAnFdinfoFileOfAProcessOnTheGpuCannotBeRead, except
  // that KFD cannot say which GPU the process uses, so its fdinfo places it.
  roots.kfd().WriteFile("4266/queues/0/gpuid", "not-a-gpu-id\n");
  AddKfdFilesForEveryGpu(&roots.kfd(), "4266");
  AddProcess(&roots.proc(), 4266, kBdfText);
  std::filesystem::create_directory(roots.proc().root() + "/4266/fdinfo/9");

  TestGpu gpu;
  WaitOutProcessListCache();
  uint32_t num_processes = 4;
  amdsmi_proc_info_t list[4] = {};
  EXPECT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list),
            AMDSMI_STATUS_FILE_ERROR);
}

TEST(GpuUnit, ProcessListKeepsAProcessOnTheGpuWhoseFdinfoTheCallerMayNotRead) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // KFD places the process on this GPU through a queue, and the caller may not
  // read its fdinfo, as for another user's process: it is listed with KFD's
  // VRAM count.
  constexpr uint64_t kKfdVram = 8 * 1024 * 1024;
  roots.kfd().WriteFile("4267/queues/0/gpuid", std::to_string(kKfdGpuId) + "\n");
  AddKfdFilesForEveryGpu(&roots.kfd(), "4267");
  roots.kfd().WriteFile("4267/vram_" + std::to_string(kKfdGpuId), std::to_string(kKfdVram));
  AddProcess(&roots.proc(), 4267, kBdfText);
  std::filesystem::permissions(roots.proc().root() + "/4267/fdinfo", std::filesystem::perms::none);

  TestGpu gpu;
  ScopedKfdNode kfd_node(kKfdGpuId, gpu.index());
  WaitOutProcessListCache();
  // Root reads files whatever their mode, so the list is read as another user.
  auto list_process = [&] {
    uint32_t num_processes = 4;
    amdsmi_proc_info_t list[4] = {};
    EXPECT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(num_processes, 1U);
    EXPECT_EQ(list[0].pid, 4267U);
    EXPECT_EQ(list[0].memory_usage.vram_mem, kKfdVram);
    return AMDSMI_STATUS_SUCCESS;
  };
  const amdsmi_status_t status = amd::smi::testing::RunAsUnprivilegedUser(list_process);
  std::filesystem::permissions(roots.proc().root() + "/4267/fdinfo",
                               std::filesystem::perms::owner_all);
  EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS);
}

TEST(GpuUnit, ProcessListLeavesOutAProcessWhoseGpusTheCallerMayNotRead) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // The caller may read neither process's KFD queue. The fdinfo of the first
  // shows this GPU; that of the second cannot be read either.
  constexpr uint32_t kShown = 4259;
  constexpr uint32_t kHidden = 4260;
  for (const uint32_t pid : {kShown, kHidden}) {
    const std::string dir = std::to_string(pid);
    roots.kfd().WriteFile(dir + "/queues/0/gpuid", std::to_string(kKfdGpuId) + "\n");
    AddKfdFilesForEveryGpu(&roots.kfd(), dir);
    std::filesystem::permissions(roots.kfd().root() + "/" + dir + "/queues/0/gpuid",
                                 std::filesystem::perms::none);
    AddProcess(&roots.proc(), pid, kBdfText);
  }
  std::filesystem::permissions(roots.proc().root() + "/4260/fdinfo", std::filesystem::perms::none);

  TestGpu gpu;
  WaitOutProcessListCache();
  // Root reads files whatever their mode, so the list is read as another user.
  auto list_readable_process = [&] {
    uint32_t num_processes = 4;
    amdsmi_proc_info_t list[4] = {};
    EXPECT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(num_processes, 1U);
    EXPECT_EQ(list[0].pid, kShown);
    return AMDSMI_STATUS_SUCCESS;
  };
  const amdsmi_status_t status = amd::smi::testing::RunAsUnprivilegedUser(list_readable_process);
  std::filesystem::permissions(roots.proc().root() + "/4260/fdinfo",
                               std::filesystem::perms::owner_all);
  EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS);
}

// A process that exits while the library reads its KFD files: `file` of its
// mock KFD directory is a FIFO, and when a read opens it, the directory is
// removed, as KFD removes an exiting process's, before the read gets a value.
// The files read after it are then missing (ENOENT), like the files an ASIC
// does not provide.
class ExitDuringKfdRead {
 public:
  ExitDuringKfdRead(const std::string& kfd_root, const std::string& pid, const std::string& file)
      : dir_(kfd_root + "/" + pid),
        removed_(kfd_root + "/removed-" + pid),
        fifo_(dir_ + "/" + file) {
    std::filesystem::remove(fifo_);
    if (mkfifo(fifo_.c_str(), 0644) != 0) {
      ADD_FAILURE() << "mkfifo(" << fifo_ << ") failed: " << strerror(errno);
      return;
    }
    remover_ = std::thread([this] { RemoveOnceOpened(); });
  }
  ~ExitDuringKfdRead() {
    if (remover_.joinable()) {
      remover_.join();
    }
    std::error_code err;
    std::filesystem::remove_all(removed_, err);
  }

  ExitDuringKfdRead(const ExitDuringKfdRead&) = delete;
  ExitDuringKfdRead& operator=(const ExitDuringKfdRead&) = delete;

  // Whether a read opened the FIFO, and so ran into the exit.
  bool ReadRanIntoTheExit() {
    if (remover_.joinable()) {
      remover_.join();
    }
    return ran_into_exit_;
  }

 private:
  void RemoveOnceOpened() {
    // Opening the FIFO to write succeeds once a read has opened it, which waits
    // for this writer.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    int fd = -1;
    while ((fd = open(fifo_.c_str(), O_WRONLY | O_NONBLOCK | O_CLOEXEC)) < 0 && errno == ENXIO &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (fd < 0) {
      return;
    }
    // Not the throwing overload: an exception on this thread ends the tests.
    std::error_code err;
    std::filesystem::rename(dir_, removed_, err);
    ran_into_exit_ = !err;
    constexpr char kValue[] = "5\n";
    const ssize_t written = write(fd, kValue, sizeof(kValue) - 1);
    static_cast<void>(written);
    close(fd);
  }

  std::string dir_;
  std::string removed_;
  std::string fifo_;
  bool ran_into_exit_ = false;  // Written by remover_ before it ends.
  std::thread remover_;
};

// Writes a process that KFD places on this test GPU through a queue.
void AddKfdProcessOnTestGpu(MockProcessRoots* roots, uint32_t pid) {
  const std::string dir = std::to_string(pid);
  roots->kfd().WriteFile(dir + "/queues/0/gpuid", std::to_string(kKfdGpuId) + "\n");
  AddKfdFilesForEveryGpu(&roots->kfd(), dir);
  AddProcess(&roots->proc(), pid, kBdfText);
}

TEST(GpuUnit, ProcessInfoOfAProcessThatExitsDuringTheReadIsNotFound) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  constexpr uint32_t kPid = 4290;
  AddKfdProcessOnTestGpu(&roots, kPid);
  TestGpu gpu;
  ScopedKfdNode kfd_node(kKfdGpuId, gpu.index());
  // Its SDMA usage is read after its VRAM, the file that places it is not.
  ExitDuringKfdRead exit(roots.kfd().root(), std::to_string(kPid),
                         "sdma_" + std::to_string(kKfdGpuId));
  amdsmi_process_info_t info{};
  EXPECT_EQ(amdsmi_get_gpu_compute_process_info_by_pid(kPid, &info), AMDSMI_STATUS_NOT_FOUND);
  EXPECT_TRUE(exit.ReadRanIntoTheExit());
}

TEST(GpuUnit, ProcessListLeavesOutAProcessThatExitsDuringTheRead) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  constexpr uint32_t kPid = 4291;
  AddKfdProcessOnTestGpu(&roots, kPid);
  TestGpu gpu;
  ScopedKfdNode kfd_node(kKfdGpuId, gpu.index());
  WaitOutProcessListCache();
  ExitDuringKfdRead exit(roots.kfd().root(), std::to_string(kPid),
                         "sdma_" + std::to_string(kKfdGpuId));
  uint32_t num_processes = 4;
  amdsmi_proc_info_t list[4] = {};
  EXPECT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(num_processes, 0U);
  EXPECT_TRUE(exit.ReadRanIntoTheExit());
}

// Lists KFD processes as KFD does, except that the first listing after
// g_listings is reset fails.
std::atomic<int> g_listings{0};
int FailFirstListing(rsmi_process_info_t* procs, uint32_t num_allocated, uint32_t* num_found) {
  return g_listings++ == 0 ? EIO : amd::smi::GetProcessInfo(procs, num_allocated, num_found);
}

class ScopedKfdProcessLister {
 public:
  explicit ScopedKfdProcessLister(SmiKfdProcessListerFn lister) {
    smi_amdgpu_set_kfd_process_lister_for_testing(lister);
  }
  ~ScopedKfdProcessLister() { smi_amdgpu_set_kfd_process_lister_for_testing(nullptr); }

  ScopedKfdProcessLister(const ScopedKfdProcessLister&) = delete;
  ScopedKfdProcessLister& operator=(const ScopedKfdProcessLister&) = delete;
};

// Reuses each GPU's process list for `ms` milliseconds, starting with no list
// kept, for the object's lifetime.
class ScopedProcessListCacheMs {
 public:
  explicit ScopedProcessListCacheMs(int64_t ms) {
    smi_amdgpu_set_process_list_cache_ms_for_testing(ms);
  }
  ~ScopedProcessListCacheMs() { smi_amdgpu_set_process_list_cache_ms_for_testing(-1); }

  ScopedProcessListCacheMs(const ScopedProcessListCacheMs&) = delete;
  ScopedProcessListCacheMs& operator=(const ScopedProcessListCacheMs&) = delete;
};

// Lists KFD processes as KFD does, counting the listings in g_listings.
int CountListing(rsmi_process_info_t* procs, uint32_t num_allocated, uint32_t* num_found) {
  ++g_listings;
  return amd::smi::GetProcessInfo(procs, num_allocated, num_found);
}

// The listings in progress, and the most there were at once.
std::atomic<int> g_listings_in_flight{0};
std::atomic<int> g_most_listings_in_flight{0};

// Lists KFD processes as CountListing() does. Until two listings have been in
// progress at once, each waits in here up to 200 ms for another to start, so
// that a test can tell whether the lists of two GPUs are read at the same time.
int CountListingWithAnother(rsmi_process_info_t* procs, uint32_t num_allocated,
                            uint32_t* num_found) {
  ++g_listings;
  const int in_flight = ++g_listings_in_flight;
  for (int most = g_most_listings_in_flight.load(); in_flight > most;) {
    if (g_most_listings_in_flight.compare_exchange_weak(most, in_flight)) {
      break;
    }
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
  while (g_most_listings_in_flight.load() < 2 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  const int err = amd::smi::GetProcessInfo(procs, num_allocated, num_found);
  --g_listings_in_flight;
  return err;
}

TEST(GpuUnit, ProcessListOfAGpuIsNeverServedFromAnotherGpusCache) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // A process on each of two GPUs, placed by its KFD queue.
  constexpr uint32_t kOnFirst = 4270;
  constexpr uint32_t kOnSecond = 4271;
  for (const auto& [pid, gpu_id, pdev] :
       {std::tuple<uint32_t, uint64_t, const char*>{kOnFirst, kKfdGpuId, kBdfText},
        std::tuple<uint32_t, uint64_t, const char*>{kOnSecond, kOtherKfdGpuId, kOtherBdfText}}) {
    roots.kfd().WriteFile(std::to_string(pid) + "/queues/0/gpuid", std::to_string(gpu_id) + "\n");
    AddKfdFilesForEveryGpu(&roots.kfd(), std::to_string(pid));
    AddProcess(&roots.proc(), pid, pdev);
  }
  TestGpu first;
  TestGpu second("card10", OtherTestBdf(), kOtherKfdGpuId);
  ScopedKfdNode first_node(kKfdGpuId, first.index());
  ScopedKfdNode second_node(kOtherKfdGpuId, second.index());
  ScopedKfdProcessLister lister(CountListing);
  // Within a minute, so a list cached for one GPU would be served for the
  // other.
  ScopedProcessListCacheMs cache_period(60000);
  g_listings = 0;
  auto listed_pid = [](amdsmi_processor_handle handle) {
    uint32_t num_processes = 4;
    amdsmi_proc_info_t list[4] = {};
    EXPECT_EQ(amdsmi_get_gpu_process_list(handle, &num_processes, list), AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(num_processes, 1U);
    return list[0].pid;
  };
  const uint32_t first_pid = listed_pid(first.handle());
  const uint32_t second_pid = listed_pid(second.handle());
  const uint32_t first_pid_again = listed_pid(first.handle());
  EXPECT_EQ(first_pid, kOnFirst);
  EXPECT_EQ(second_pid, kOnSecond);
  EXPECT_EQ(first_pid_again, kOnFirst);
  // The first two calls listed the processes; the third got its GPU's list
  // from that GPU's cache.
  EXPECT_EQ(g_listings.load(), 2);
}

TEST(GpuUnit, ProcessListByPidLeavesOutOnlyAGpuWhoseListFails) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // KFD places the process on the second GPU through a queue.
  constexpr uint32_t kPid = 4261;
  roots.kfd().WriteFile("4261/queues/0/gpuid", std::to_string(kOtherKfdGpuId) + "\n");
  AddKfdFilesForEveryGpu(&roots.kfd(), "4261");
  AddProcess(&roots.proc(), kPid, kOtherBdfText);

  TestGpu failing;
  TestGpu other("card10", OtherTestBdf(), kOtherKfdGpuId);
  ScopedKfdNode kfd_node(kOtherKfdGpuId, other.index());
  WaitOutProcessListCache();
  // The first GPU's list fails, as when reading KFD's process directory fails.
  g_listings = 0;
  ScopedKfdProcessLister lister(FailFirstListing);
  amdsmi_processor_handle handles[] = {failing.handle(), other.handle()};
  uint32_t num_pids = 4;
  amdsmi_proc_info_by_pid_t by_pid[4] = {};
  const amdsmi_status_t status = amdsmi_get_gpu_process_list_by_pid(handles, 2, by_pid, &num_pids);
  // Both GPUs' lists were read: the first one's failed, the second one's did not.
  EXPECT_EQ(g_listings.load(), 2);
  ASSERT_EQ(status, AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(num_pids, 1U);
  EXPECT_EQ(by_pid[0].pid, kPid);
  ASSERT_EQ(by_pid[0].num_gpus, 1U);
  EXPECT_EQ(by_pid[0].gpus[0].gpu_index, other.index());
}

TEST(GpuUnit, ProcessListByPidSucceedsWhenTheOnlyListReadIsEmpty) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // No process uses a GPU, so the second GPU's list is read and empty.
  TestGpu failing;
  TestGpu other("card10", OtherTestBdf(), kOtherKfdGpuId);
  ScopedKfdNode kfd_node(kOtherKfdGpuId, other.index());
  WaitOutProcessListCache();
  // The first GPU's list fails, as when reading KFD's process directory fails.
  g_listings = 0;
  ScopedKfdProcessLister lister(FailFirstListing);
  amdsmi_processor_handle handles[] = {failing.handle(), other.handle()};
  uint32_t num_pids = 4;
  amdsmi_proc_info_by_pid_t by_pid[4] = {};
  const amdsmi_status_t status = amdsmi_get_gpu_process_list_by_pid(handles, 2, by_pid, &num_pids);
  // A list was read, so the first one's error is not returned.
  EXPECT_EQ(g_listings.load(), 2);
  EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(num_pids, 0U);
}

TEST(GpuUnit, ProcessListByPidNamesAProcessWhicheverGpuComesFirst) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // KFD places the process on both GPUs through queues, but only the second
  // GPU has its KFD files and its fdinfo, so the first one's list has no name
  // for it.
  constexpr uint32_t kPid = 4262;
  roots.kfd().WriteFile("4262/queues/0/gpuid", std::to_string(kKfdGpuId) + "\n");
  roots.kfd().WriteFile("4262/queues/1/gpuid", std::to_string(kOtherKfdGpuId) + "\n");
  const std::string other_id = std::to_string(kOtherKfdGpuId);
  roots.kfd().WriteFile("4262/vram_" + other_id, "0\n");
  roots.kfd().WriteFile("4262/sdma_" + other_id, "0\n");
  AddProcess(&roots.proc(), kPid, kOtherBdfText);
  roots.proc().WriteFile("4262/cgroup", "0::/lxc/web01\n");
  TestGpu first;
  TestGpu second("card10", OtherTestBdf(), kOtherKfdGpuId);
  ScopedKfdNode first_node(kKfdGpuId, first.index());
  ScopedKfdNode second_node(kOtherKfdGpuId, second.index());

  for (const auto& handles :
       {std::vector<amdsmi_processor_handle>{first.handle(), second.handle()},
        std::vector<amdsmi_processor_handle>{second.handle(), first.handle()}}) {
    WaitOutProcessListCache();
    uint32_t num_pids = 4;
    amdsmi_proc_info_by_pid_t by_pid[4] = {};
    std::vector<amdsmi_processor_handle> order = handles;
    ASSERT_EQ(amdsmi_get_gpu_process_list_by_pid(order.data(), 2, by_pid, &num_pids),
              AMDSMI_STATUS_SUCCESS);
    ASSERT_EQ(num_pids, 1U);
    EXPECT_EQ(by_pid[0].pid, kPid);
    EXPECT_EQ(by_pid[0].num_gpus, 2U);
    EXPECT_STREQ(by_pid[0].name, "/usr/bin/fake_gpu_app")
        << "first GPU " << (handles[0] == first.handle() ? "without" : "with") << " the name";
    EXPECT_STREQ(by_pid[0].container_name, "web01");
  }
}

// KFD's directories are named by the kernel, but a name that is a number too
// large for a PID is skipped rather than thrown out of the C API or wrapped to
// another PID.
TEST(GpuUnit, ProcessListSkipsAKfdDirectoryNamedByANumberTooLargeForAPid) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  constexpr uint32_t kPid = 4276;
  AddKfdProcessOnTestGpu(&roots, kPid);
  for (const char* name : {"99999999999999999999", "4294967296", "pid:99999999999999999999-id:1",
                           "pid:4294967296-id:1"}) {
    AddKfdFilesForEveryGpu(&roots.kfd(), name);
  }
  TestGpu gpu;
  ScopedKfdNode kfd_node(kKfdGpuId, gpu.index());
  rsmi_process_info_t procs[8] = {};
  uint32_t num_items = 8;
  ASSERT_NO_THROW(EXPECT_EQ(amd::smi::GetProcessInfo(procs, num_items, &num_items), 0));
  ASSERT_EQ(num_items, 1U);
  EXPECT_EQ(procs[0].process_id, kPid);
  WaitOutProcessListCache();
  uint32_t num_processes = 4;
  amdsmi_proc_info_t list[4] = {};
  ASSERT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(num_processes, 1U);
  EXPECT_EQ(list[0].pid, kPid);
}

// Without a KFD process, a listing reads no memory sizes, so an idle poll stays
// as cheap as the listing.
TEST(GpuUnit, ProcessListWithoutKfdProcessesReadsNoMemorySizes) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  roots.topology().WriteFile("0/mem_banks/0/properties",
                             "heap_type 1\nsize_in_bytes 14040223744\n");
  TestGpu gpu;
  gpu.WriteSysfsFile("device/mem_info_vram_total", "536870912\n");
  ScopedKfdNode kfd_node(kKfdGpuId, gpu.index());
  amd::smi::testing::ScopedFileWatch watch(roots.topology().root() + "/0/mem_banks/0/properties",
                                           IN_OPEN);
  amd::smi::testing::ScopedFileWatch vram_watch(gpu.SysfsPath("device/mem_info_vram_total"),
                                                IN_OPEN);
  if (!watch.IsAvailable() || !vram_watch.IsAvailable()) {
    GTEST_SKIP() << "inotify cannot watch the mock KFD topology and sysfs";
  }
  WaitOutProcessListCache();
  uint32_t num_processes = 4;
  amdsmi_proc_info_t list[4] = {};
  ASSERT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(num_processes, 0U);
  EXPECT_EQ(watch.OpenCount(), 0U);
  EXPECT_EQ(vram_watch.OpenCount(), 0U);
  // With a process, the listing reads them, as the watches see.
  AddKfdProcessOnTestGpu(&roots, 4277);
  WaitOutProcessListCache();
  num_processes = 4;
  ASSERT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(num_processes, 1U);
  EXPECT_GT(watch.OpenCount(), 0U);
  EXPECT_GT(vram_watch.OpenCount(), 0U);
}

TEST(GpuUnit, ProcessGpusCountsTheGpusOfAProcessWithoutAList) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  constexpr uint32_t kPid = 4263;
  AddKfdProcessOnTestGpu(&roots, kPid);
  TestGpu gpu;
  ScopedKfdNode kfd_node(kKfdGpuId, gpu.index());
  // The count call, with no list, reports the one GPU the process uses.
  uint32_t count = 0;
  EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kPid, nullptr, &count), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(count, 1U);
  // A list of that size gets the GPU's index.
  uint32_t index = std::numeric_limits<uint32_t>::max();
  EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kPid, &index, &count), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(count, 1U);
  EXPECT_EQ(index, gpu.index());
  // A process that does not run uses no GPU.
  EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kPid + 1, nullptr, &count), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(count, 0U);
}

TEST(GpuUnit, ProcessListsOfTwoGpusReadAtOnceHoldEachGpusOwnUsage) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // One process on both GPUs, through a queue on each, with a DRM client on
  // each that holds a different amount of VRAM.
  constexpr uint32_t kPid = 4264;
  roots.kfd().WriteFile("4264/queues/0/gpuid", std::to_string(kKfdGpuId) + "\n");
  roots.kfd().WriteFile("4264/queues/1/gpuid", std::to_string(kOtherKfdGpuId) + "\n");
  AddKfdFilesForEveryGpu(&roots.kfd(), "4264");
  AddProcess(&roots.proc(), kPid, kBdfText);
  roots.proc().WriteFile(
      "4264/fdinfo/4", std::string("pos:\t0\ndrm-driver:\tamdgpu\ndrm-client-id:\t8\ndrm-pdev:\t") +
                           kOtherBdfText + "\ndrm-memory-vram:\t3072 KiB\n");
  TestGpu first;
  TestGpu second("card10", OtherTestBdf(), kOtherKfdGpuId);
  ScopedKfdNode first_node(kKfdGpuId, first.index());
  ScopedKfdNode second_node(kOtherKfdGpuId, second.index());
  ScopedKfdProcessLister lister(CountListingWithAnother);
  // No list is reused, so that every call reads the processes anew.
  ScopedProcessListCacheMs cache_period(0);
  g_listings = 0;
  g_listings_in_flight = 0;
  g_most_listings_in_flight = 0;

  // Once both have started, each thread lists its GPU kCallsEach times, each
  // time from a new listing, while the other does so for the other GPU.
  constexpr int kCallsEach = 10;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  std::atomic<int> wrong_lists{0};
  std::atomic<int> started{0};
  auto list_gpu = [&wrong_lists, &started, deadline](amdsmi_processor_handle handle, uint64_t vram,
                                                     int* calls) {
    ++started;
    while (started.load() < 2) {
      std::this_thread::yield();
    }
    while (*calls < kCallsEach && std::chrono::steady_clock::now() < deadline) {
      ++*calls;
      uint32_t num_processes = 4;
      amdsmi_proc_info_t list[4] = {};
      if (amdsmi_get_gpu_process_list(handle, &num_processes, list) != AMDSMI_STATUS_SUCCESS ||
          num_processes != 1 || list[0].pid != kPid || list[0].memory_usage.vram_mem != vram) {
        ++wrong_lists;
      }
    }
  };
  int first_calls = 0;
  int second_calls = 0;
  std::thread first_thread(list_gpu, first.handle(), kVram, &first_calls);
  std::thread second_thread(list_gpu, second.handle(), 3 * kVram, &second_calls);
  first_thread.join();
  second_thread.join();
  EXPECT_EQ(wrong_lists.load(), 0);
  EXPECT_EQ(first_calls, kCallsEach);
  EXPECT_EQ(second_calls, kCallsEach);
  EXPECT_GE(g_listings.load(), 2 * kCallsEach);
  // The two GPUs' lists were read at the same time, not one after the other.
  EXPECT_EQ(g_most_listings_in_flight.load(), 2);
}

// Fails every listing: the first with EIO, the others because the caller may
// not read KFD's process directory.
int FailEveryListing(rsmi_process_info_t*, uint32_t, uint32_t*) {
  return g_listings++ == 0 ? EIO : EACCES;
}

TEST(GpuUnit, ProcessListByPidReturnsTheFirstErrorWhenNoGpuListIsRead) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  TestGpu first;
  TestGpu second("card10", OtherTestBdf(), kOtherKfdGpuId);
  ScopedKfdNode kfd_node(kOtherKfdGpuId, second.index());
  WaitOutProcessListCache();
  g_listings = 0;
  ScopedKfdProcessLister lister(FailEveryListing);
  amdsmi_processor_handle handles[] = {first.handle(), second.handle()};
  uint32_t num_pids = 4;
  amdsmi_proc_info_by_pid_t by_pid[4] = {};
  const amdsmi_status_t status = amdsmi_get_gpu_process_list_by_pid(handles, 2, by_pid, &num_pids);
  // Both GPUs' lists were read; the first one's error (EIO) is returned.
  EXPECT_EQ(g_listings.load(), 2);
  EXPECT_EQ(status, AMDSMI_STATUS_UNEXPECTED_SIZE);
}

}  // namespace

// A read of KFD's process directory that fails would leave out the processes
// after it, so the listing fails: with EIO's status, and NOT_SUPPORTED where a
// seccomp profile refuses the read (EPERM or ENOSYS), as for /proc in a PID
// namespace.
TEST(GpuUnit, ProcessListingFailsWhenKfdsProcessDirectoryCannotBeRead) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  AddKfdProcessOnTestGpu(&roots, 4290);
  uint32_t num_items = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(num_items, 1U);
  struct Failure {
    int err;
    amdsmi_status_t status;
  };
  for (const Failure& failure :
       {Failure{EIO, AMDSMI_STATUS_UNEXPECTED_SIZE}, Failure{EPERM, AMDSMI_STATUS_NOT_SUPPORTED},
        Failure{ENOSYS, AMDSMI_STATUS_NOT_SUPPORTED}}) {
    const amdsmi_status_t status = amd::smi::testing::RunWithCallsRefused(
        [&] { return amd::smi::testing::RefuseDirectoryReads(failure.err); },
        [&] {
          uint32_t count = 0;
          EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &count), failure.status)
              << std::strerror(failure.err);
          return AMDSMI_STATUS_SUCCESS;
        });
    if (status == AMDSMI_STATUS_NOT_SUPPORTED) {
      GTEST_SKIP() << "A seccomp filter cannot be set";
    }
    EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS) << std::strerror(failure.err);
  }
}

namespace {

// The errno a failed directory read is reported as, as DirReadErrno() maps it:
// ENOTSUP where a seccomp profile refuses the read (EPERM or ENOSYS), and the
// read's own error otherwise.
int ExpectedReadErr(int err) { return (err == EPERM || err == ENOSYS) ? ENOTSUP : err; }

// Puts process `pid` on the GPU of KFD id `gpu_id` and PCI address `pdev`
// through a KFD queue.
void AddProcessOnGpu(MockProcessRoots* roots, uint32_t pid, uint64_t gpu_id, const char* pdev) {
  roots->kfd().WriteFile(std::to_string(pid) + "/queues/0/gpuid", std::to_string(gpu_id) + "\n");
  AddKfdFilesForEveryGpu(&roots->kfd(), std::to_string(pid));
  AddProcess(&roots->proc(), pid, pdev);
}

}  // namespace

// A call over several GPUs lists the KFD processes once: the GPUs' lists share
// the first listing that succeeds, and each GPU still gets its own processes. A
// list of one GPU after the call lists them again.
TEST(GpuUnit, ProcessListByPidListsTheKfdProcessesOnce) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  constexpr uint32_t kOnFirst = 4272;
  constexpr uint32_t kOnSecond = 4273;
  AddProcessOnGpu(&roots, kOnFirst, kKfdGpuId, kBdfText);
  AddProcessOnGpu(&roots, kOnSecond, kOtherKfdGpuId, kOtherBdfText);
  TestGpu first;
  TestGpu second("card10", OtherTestBdf(), kOtherKfdGpuId);
  ScopedKfdNode first_node(kKfdGpuId, first.index());
  ScopedKfdNode second_node(kOtherKfdGpuId, second.index());
  ScopedKfdProcessLister lister(CountListing);
  ScopedProcessListCacheMs cache_period(0);
  g_listings = 0;
  amdsmi_processor_handle handles[] = {first.handle(), second.handle()};
  uint32_t num_pids = 4;
  amdsmi_proc_info_by_pid_t by_pid[4] = {};
  ASSERT_EQ(amdsmi_get_gpu_process_list_by_pid(handles, 2, by_pid, &num_pids),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(g_listings.load(), 1);
  ASSERT_EQ(num_pids, 2U);
  std::map<uint32_t, uint32_t> gpu_of;
  for (uint32_t i = 0; i < num_pids; ++i) {
    ASSERT_EQ(by_pid[i].num_gpus, 1U) << "pid " << by_pid[i].pid;
    gpu_of[by_pid[i].pid] = by_pid[i].gpus[0].gpu_index;
  }
  EXPECT_EQ(gpu_of[kOnFirst], first.index());
  EXPECT_EQ(gpu_of[kOnSecond], second.index());
  // The call's scope ended with it.
  EXPECT_EQ(SmiKfdListingScope::Current(), nullptr);
  uint32_t num_processes = 4;
  amdsmi_proc_info_t list[4] = {};
  EXPECT_EQ(amdsmi_get_gpu_process_list(first.handle(), &num_processes, list),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(g_listings.load(), 2);
}

namespace {

// A call over several GPUs builds a later GPU's list from the first GPU's
// listing, which is as old as that read, so it does not keep that list for the
// cache period: a list of that GPU after the call lists the processes again, and
// finds one that started after the call. The GPU that listed keeps its list.
// `is_kfd_process_on_first` picks which of the two places that keep a list the
// call reaches: with a process in the listing, the one after the list is built;
// without, the one for an empty listing.
void ExpectOnlyTheListingGpuKeepsItsList(bool is_kfd_process_on_first) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  constexpr uint32_t kOnFirst = 4278;
  constexpr uint32_t kStartedLater = 4279;
  if (is_kfd_process_on_first) {
    AddProcessOnGpu(&roots, kOnFirst, kKfdGpuId, kBdfText);
  }
  TestGpu first;
  TestGpu second("card10", OtherTestBdf(), kOtherKfdGpuId);
  ScopedKfdNode first_node(kKfdGpuId, first.index());
  ScopedKfdNode second_node(kOtherKfdGpuId, second.index());
  ScopedKfdProcessLister lister(CountListing);
  // A minute, so that a list kept by the call would be served below.
  ScopedProcessListCacheMs cache_period(60000);
  g_listings = 0;
  amdsmi_processor_handle handles[] = {first.handle(), second.handle()};
  uint32_t num_pids = 4;
  amdsmi_proc_info_by_pid_t by_pid[4] = {};
  ASSERT_EQ(amdsmi_get_gpu_process_list_by_pid(handles, 2, by_pid, &num_pids),
            AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(g_listings.load(), 1);
  ASSERT_EQ(num_pids, is_kfd_process_on_first ? 1U : 0U);

  AddProcessOnGpu(&roots, kStartedLater, kOtherKfdGpuId, kOtherBdfText);
  uint32_t num_processes = 4;
  amdsmi_proc_info_t list[4] = {};
  ASSERT_EQ(amdsmi_get_gpu_process_list(second.handle(), &num_processes, list),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(g_listings.load(), 2) << "the second GPU's list was kept by the call";
  ASSERT_EQ(num_processes, 1U);
  EXPECT_EQ(list[0].pid, kStartedLater);

  num_processes = 4;
  ASSERT_EQ(amdsmi_get_gpu_process_list(first.handle(), &num_processes, list),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(g_listings.load(), 2) << "the first GPU's list was not kept";
  EXPECT_EQ(num_processes, is_kfd_process_on_first ? 1U : 0U);
}

}  // namespace

TEST(GpuUnit, ProcessListByPidKeepsOnlyTheListOfTheGpuThatListed) {
  ExpectOnlyTheListingGpuKeepsItsList(true);
}

TEST(GpuUnit, ProcessListByPidKeepsOnlyTheEmptyListOfTheGpuThatListed) {
  ExpectOnlyTheListingGpuKeepsItsList(false);
}

// A scope made inside another starts without a listing, and once it ends the
// outer one is the thread's scope again, with its listing.
TEST(GpuUnit, ProcessListingScopesNest) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  AddProcessOnGpu(&roots, 4275, kKfdGpuId, kBdfText);
  TestGpu gpu;
  ScopedKfdNode kfd_node(kKfdGpuId, gpu.index());
  ScopedKfdProcessLister lister(CountListing);
  ScopedProcessListCacheMs cache_period(0);
  g_listings = 0;
  auto list_processes = [&] {
    uint32_t num_processes = 4;
    amdsmi_proc_info_t list[4] = {};
    EXPECT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(num_processes, 1U);
  };
  ASSERT_EQ(SmiKfdListingScope::Current(), nullptr);
  {
    SmiKfdListingScope outer;
    list_processes();
    EXPECT_EQ(g_listings.load(), 1);
    {
      SmiKfdListingScope inner;
      EXPECT_EQ(SmiKfdListingScope::Current(), &inner);
      EXPECT_FALSE(inner.listing.has_value());
      list_processes();
      EXPECT_EQ(g_listings.load(), 2);
    }
    EXPECT_EQ(SmiKfdListingScope::Current(), &outer);
    list_processes();
    EXPECT_EQ(g_listings.load(), 2);
  }
  EXPECT_EQ(SmiKfdListingScope::Current(), nullptr);
}

// A listing that finds no KFD process is shared too.
TEST(GpuUnit, ProcessListByPidSharesAListingWithoutProcesses) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  TestGpu first;
  TestGpu second("card10", OtherTestBdf(), kOtherKfdGpuId);
  ScopedKfdNode first_node(kKfdGpuId, first.index());
  ScopedKfdNode second_node(kOtherKfdGpuId, second.index());
  ScopedKfdProcessLister lister(CountListing);
  ScopedProcessListCacheMs cache_period(0);
  g_listings = 0;
  amdsmi_processor_handle handles[] = {first.handle(), second.handle()};
  uint32_t num_pids = 4;
  amdsmi_proc_info_by_pid_t by_pid[4] = {};
  ASSERT_EQ(amdsmi_get_gpu_process_list_by_pid(handles, 2, by_pid, &num_pids),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(num_pids, 0U);
  EXPECT_EQ(g_listings.load(), 1);
}

// The listing a scope shares is its own thread's: while one thread's scope
// holds a listing, another thread's list of the same GPU lists the processes
// itself.
TEST(GpuUnit, ProcessListingScopeSharesOnlyWithinItsThread) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  AddProcessOnGpu(&roots, 4274, kKfdGpuId, kBdfText);
  TestGpu gpu;
  ScopedKfdNode kfd_node(kKfdGpuId, gpu.index());
  ScopedKfdProcessLister lister(CountListing);
  // So that the second list is not served from the first one's cache.
  ScopedProcessListCacheMs cache_period(0);
  g_listings = 0;
  auto list_processes = [&] {
    uint32_t num_processes = 4;
    amdsmi_proc_info_t list[4] = {};
    EXPECT_EQ(amdsmi_get_gpu_process_list(gpu.handle(), &num_processes, list),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(num_processes, 1U);
  };
  std::promise<void> listed;
  std::promise<void> done;
  std::future<void> listed_future = listed.get_future();
  std::future<void> done_future = done.get_future();
  std::thread with_scope([&] {
    SmiKfdListingScope scope;
    list_processes();
    listed.set_value();
    done_future.wait();
  });
  listed_future.wait();
  EXPECT_EQ(g_listings.load(), 1);
  list_processes();
  EXPECT_EQ(g_listings.load(), 2);
  done.set_value();
  with_scope.join();
}

// A failed read of a directory in the KFD process root, as #18182: the three
// places that read a process's KFD directory report it, rather than return the
// GPUs read before the failure as success. The lookups run against the mock
// KFD root through the initial PID namespace, whose mock /proc keeps them on
// that path, and each fails with the read's own error (EIO), or ENOTSUP where
// a seccomp profile refuses the read (EPERM or ENOSYS), as DirReadErrno() maps
// it.
TEST(GpuUnit, KfdProcessDirectoryReadFailureIsReported) {
  ScopedAmdsmiInit smi_init;
  MockProcessRoots roots;
  // A process on this GPU, with a secondary context that has its own queue and
  // its vram file: the reads of the process's directory and of its context's
  // queue directory are the ones that must fail below.
  constexpr uint32_t kPid = 4295;
  const std::string dir = std::to_string(kPid);
  roots.kfd().WriteFile(dir + "/queues/0/gpuid", std::to_string(kKfdGpuId) + "\n");
  roots.kfd().WriteFile(dir + "/context_0/queues/0/gpuid", std::to_string(kOtherKfdGpuId) + "\n");
  AddKfdFilesForEveryGpu(&roots.kfd(), dir);
  roots.kfd().WriteFile(dir + "/context_0/vram_" + std::to_string(kOtherKfdGpuId), "1\n");
  AddProcess(&roots.proc(), kPid, kBdfText);
  TestGpu gpu;
  ScopedKfdNode kfd_node(kKfdGpuId, gpu.index());
  // Each call fails at a directory read of the process's directory: the GPU
  // lookup, the per-GPU list and the per-process list each read a directory
  // there. The first one to read the process's directory fails; the later ones
  // either reuse the failed read or read the directory again and fail too.
  for (const int err : {EIO, EPERM, ENOSYS}) {
    const int expected = ExpectedReadErr(err);
    const amdsmi_status_t status = amd::smi::testing::RunWithCallsRefused(
        [err] { return amd::smi::testing::RefuseDirectoryReads(err); },
        [kPid, expected, err] {
          std::unordered_set<uint64_t> held;
          EXPECT_EQ(amd::smi::GetKfdGpuIdsForPid(kPid, &held), expected)
              << std::strerror(err);
          EXPECT_EQ(amd::smi::GetProcessGPUs(kPid, &held), expected) << std::strerror(err);
          rsmi_process_info_t info{};
          std::unordered_set<uint64_t> gpu_set{kKfdGpuId, kOtherKfdGpuId};
          EXPECT_EQ(amd::smi::GetProcessInfoForPID(kPid, &info, &gpu_set), expected)
              << std::strerror(err);
          return AMDSMI_STATUS_SUCCESS;
        });
    if (status == AMDSMI_STATUS_NOT_SUPPORTED) {
      GTEST_SKIP() << "A seccomp filter cannot be set";
    }
    EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS) << std::strerror(err);
  }
}
