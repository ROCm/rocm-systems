// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Reads the processes of a PID namespace other than the initial one, as in a
// container, from a mock /proc, so that the namespaced listing, GPU lookup and
// process lists run without a GPU, a container or another process. A mock fd
// links to a character device of this machine, which the library's stat of
// the fd then reports as it would through /proc/<pid>/fd.

#include <dirent.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "amd_smi/impl/amd_smi_test_overrides.h"
#include "rocm_smi/rocm_smi_device.h"
#include "rocm_smi/rocm_smi_kfd.h"
#include "rocm_smi/rocm_smi_main.h"
#include "rocm_smi/rocm_smi_utils.h"
#include "test_fixture_utils.h"
#include "test_seccomp_utils.h"

namespace {

using amd::smi::AMDSmiDrm;
using amd::smi::AMDSmiGPUDevice;
using amd::smi::testing::RefuseCalls;
using amd::smi::testing::Refused;
using amd::smi::testing::RefuseDirectoryOpens;
using amd::smi::testing::RefuseDirectoryReads;
using amd::smi::testing::RefuseOpensWith;
using amd::smi::testing::RefuseReads;
using amd::smi::testing::RefuseStatCalls;
using amd::smi::testing::RunWithCallsRefused;
using amd::smi::testing::ScopedOverride;
using amd::smi::testing::ScopedProcessorRegistration;

// A GPU no machine is likely to have, by address and by KFD id, and the KFD id
// of a second one. A queue doorbell's mmap offset holds the KFD id in 16 bits.
constexpr char kBdfText[] = "0000:fe:1e.3";
constexpr char kOtherBdfText[] = "0000:fd:00.0";
constexpr uint64_t kKfdGpuId = 41671;
constexpr uint64_t kOtherKfdGpuId = 52813;
constexpr uint64_t kUnknownKfdGpuId = 1239;
constexpr uint64_t kNotAvailable64 = std::numeric_limits<uint64_t>::max();
constexpr uint32_t kNotAvailable32 = std::numeric_limits<uint32_t>::max();

amdsmi_bdf_t TestBdf() {
  amdsmi_bdf_t bdf{};
  bdf.bus_number = 0xfe;
  bdf.device_number = 0x1e;
  bdf.function_number = 3;
  return bdf;
}

// A character device of this machine: its device number, and the device of its
// file system and its inode, which /proc/<pid>/maps shows for a mapping of it.
struct CharDevice {
  std::string path;
  uint32_t major = 0;
  uint32_t minor = 0;
  uint32_t fs_major = 0;
  uint32_t fs_minor = 0;
  uint64_t inode = 0;
};

// stat(), not statx(), so that the tests that use it run where statx() is
// refused, as the library's reads must.
std::optional<CharDevice> StatCharDevice(const char* path) {
  struct stat st{};
  if (stat(path, &st) != 0 || !S_ISCHR(st.st_mode)) {
    return std::nullopt;
  }
  return CharDevice{
      path, major(st.st_rdev), minor(st.st_rdev), major(st.st_dev), minor(st.st_dev), st.st_ino};
}

// Stand in for the two GPUs' render nodes, /dev/zero and /dev/full: they share
// a major, as render nodes do, and have minors other than 0 (a device without a
// known render node has minor 0). /dev/kfd's stand-in has another major.
struct GpuFiles {
  CharDevice kfd;
  CharDevice render_node;
  CharDevice other_render_node;
};

std::optional<GpuFiles> FindGpuFiles() {
  const auto node = StatCharDevice("/dev/zero");
  const auto other_node = StatCharDevice("/dev/full");
  if (!node || !other_node || node->major != other_node->major || node->minor == 0 ||
      other_node->minor == 0) {
    return std::nullopt;
  }
  for (const char* path : {"/dev/ptmx", "/dev/tty", "/dev/console"}) {
    const auto kfd = StatCharDevice(path);
    if (kfd && kfd->major != node->major) {
      return GpuFiles{*kfd, *node, *other_node};
    }
  }
  return std::nullopt;
}

// Which GPU's render node a mock process holds open.
enum class Node { kNone, kThisGpu, kOtherGpu };

// A PID namespace's /proc with GPU processes, and the GPUs they use: the
// rocm_smi device at sysfs/card9 with this test GPU's address, KFD id and render
// node, the one at sysfs/card10 with the other GPU's KFD id and render node, and
// entries in KFD's node map as discovery makes for real GPUs. A mock KFD process
// tree has a directory for each of the namespace's PIDs, as the host's processes
// of those PIDs would; the namespace's reads must not use them.
class MockPidNamespace {
 public:
  explicit MockPidNamespace(const GpuFiles& files)
      : files_(files),
        rocm_device_(sysfs_.root() + "/card9"),
        other_rocm_device_(sysfs_.root() + "/card10"),
        kfd_node_(kKfdGpuId, rocm_device_.index()),
        other_kfd_node_(kOtherKfdGpuId, other_rocm_device_.index()),
        gpu_device_(rocm_device_.index(), "card9", TestBdf(), drm_),
        registration_(&gpu_device_),
        amdsmi_proc_root_(amd::smi::test_hooks::ProcRoot, amd::smi::test_hooks::SetProcRoot,
                          proc_.root()),
        topology_root_(amd::smi::test_hooks::KfdNodesPathRoot,
                       amd::smi::test_hooks::SetKfdNodesPathRoot, topology_.root()) {
    auto& devices = amd::smi::RocmSMI::getInstance().devices();
    devices[rocm_device_.index()]->set_kfd_gpu_id(kKfdGpuId);
    devices[rocm_device_.index()]->set_drm_render_minor(files_.render_node.minor);
    devices[other_rocm_device_.index()]->set_kfd_gpu_id(kOtherKfdGpuId);
    devices[other_rocm_device_.index()]->set_drm_render_minor(files_.other_render_node.minor);
    WriteDevices(true);
    amd::smi::SetProcPathRootForTesting(proc_.root().c_str());
    amd::smi::SetKFDProcPathRootForTesting(kfd_.root().c_str());
  }
  ~MockPidNamespace() {
    amd::smi::SetKFDProcPathRootForTesting(nullptr);
    amd::smi::SetProcPathRootForTesting(nullptr);
    // So that the tree can be removed.
    for (const std::string& path : restricted_) {
      chmod(path.c_str(), 0755);
    }
  }

  MockPidNamespace(const MockPidNamespace&) = delete;
  MockPidNamespace& operator=(const MockPidNamespace&) = delete;

  uint32_t index() const { return rocm_device_.index(); }
  uint32_t other_index() const { return other_rocm_device_.index(); }
  amdsmi_processor_handle handle() const { return registration_.handle(); }

  // Adds process `pid`: with /dev/kfd open if `kfd`; with the render node of the
  // GPU `node` names open, its DRM client holding `vram_kib` KiB of VRAM; and
  // with a queue doorbell of the GPU of KFD id `doorbell_gpu` mapped from its
  // /dev/kfd unless that id is 0.
  void AddProcess(uint32_t pid, bool kfd, Node node, uint64_t doorbell_gpu, uint64_t vram_kib = 0) {
    const std::string dir = std::to_string(pid);
    const std::string path = proc_.root() + "/" + dir;
    std::filesystem::create_directories(path + "/fd");
    std::filesystem::create_directories(path + "/fdinfo");
    std::filesystem::create_symlink("/usr/bin/fake_namespace_app", path + "/exe");
    proc_.WriteFile(dir + "/cgroup", "0::/\n");
    // A file that is not a device, as every process holds some.
    std::filesystem::create_symlink(proc_.root() + "/devices", path + "/fd/0");
    if (kfd) {
      std::filesystem::create_symlink(files_.kfd.path, path + "/fd/3");
    }
    if (node != Node::kNone) {
      const bool other = node == Node::kOtherGpu;
      std::filesystem::create_symlink(
          other ? files_.other_render_node.path : files_.render_node.path, path + "/fd/4");
      proc_.WriteFile(dir + "/fdinfo/4",
                      "pos:\t0\ndrm-driver:\tamdgpu\ndrm-client-id:\t" + dir + "\ndrm-pdev:\t" +
                          (other ? kOtherBdfText : kBdfText) + "\ndrm-memory-vram:\t" +
                          std::to_string(vram_kib) +
                          " KiB\ndrm-memory-gtt:\t2 MiB\ndrm-memory-cpu:\t3 KiB\n");
    }
    proc_.WriteFile(dir + "/maps", Maps(doorbell_gpu));
    kfd_.WriteFile(dir + "/vram_" + std::to_string(kKfdGpuId), "7\n");
  }

  // Writes /proc/devices, which lists /dev/kfd's major once amdgpu has loaded.
  void WriteDevices(bool is_kfd_loaded) {
    WriteDevicesWithKfdMajor(is_kfd_loaded ? files_.kfd.major : 0);
  }

  // Writes `text` as /proc/devices.
  void WriteDevicesText(const std::string& text) { proc_.WriteFile("devices", text); }

  // Lists /dev/kfd under major `major` in /proc/devices, as after amdgpu
  // reloads and registers it anew; not at all if `major` is 0.
  // The lines are as the kernel writes them ("%3d %s"), among others that are
  // not kfd or drm: names that start with kfd and drm, and a block device named
  // kfd.
  void WriteDevicesWithKfdMajor(uint32_t major) {
    auto line = [](uint32_t number, const char* name) {
      char text[64];
      snprintf(text, sizeof(text), "%3u %s\n", number, name);
      return std::string(text);
    };
    std::string devices = "Character devices:\n" + line(1, "mem") + line(5, "/dev/tty");
    if (major != 0) {
      devices += line(major, "kfd");
    }
    devices += line(files_.render_node.major, "drm") + line(kDrmLookalikeMajor, "drm_dp_aux") +
               line(kLookalikeMajor, "kfdx") + "\nBlock devices:\n" + line(7, "loop") +
               line(kBlockKfdMajor, "kfd");
    proc_.WriteFile("devices", devices);
  }

  // The majors of the devices named kfdx and drm_dp_aux, and of the block
  // device named kfd.
  static constexpr uint32_t kLookalikeMajor = 509;
  static constexpr uint32_t kDrmLookalikeMajor = 507;
  static constexpr uint32_t kBlockKfdMajor = 508;

  // Makes process `pid` open /dev/kfd, as the ROCm runtime does when it starts.
  void OpenKfd(uint32_t pid) {
    std::filesystem::create_symlink(files_.kfd.path,
                                    proc_.root() + "/" + std::to_string(pid) + "/fd/3");
  }

  // Makes process `pid` close /dev/kfd, or the render node it holds open.
  void CloseKfd(uint32_t pid) { std::filesystem::remove(FdPath(pid, 3)); }
  void CloseRenderNode(uint32_t pid) { std::filesystem::remove(FdPath(pid, 4)); }

  // Removes /proc/devices, as from a /proc mounted with subset=pid.
  void RemoveDevices() { std::filesystem::remove(proc_.root() + "/devices"); }

  // Makes /proc/devices one that a caller without CAP_DAC_OVERRIDE cannot open.
  void DenyDevices() { Restrict("devices", 0); }

  // Makes /proc one that such a caller can open files in but not list.
  void DenyProcListing() { Restrict("", 0111); }

  // Makes /proc/devices a directory, which opens but fails to read (EISDIR).
  void BreakDevices() {
    std::filesystem::remove(proc_.root() + "/devices");
    std::filesystem::create_directory(proc_.root() + "/devices");
  }

  // Points the library at a /proc that is not there, as where none is mounted.
  void UnmountProc() {
    missing_proc_ = proc_.root() + "/not-mounted";
    amd::smi::SetProcPathRootForTesting(missing_proc_.c_str());
  }

  // Makes process `pid`'s maps a directory, which opens but fails to read
  // (EISDIR), as the maps of a process reaped meanwhile does (ESRCH).
  void BreakMaps(uint32_t pid) {
    const std::string path = proc_.root() + "/" + std::to_string(pid) + "/maps";
    std::filesystem::remove(path);
    std::filesystem::create_directory(path);
  }

  // Moves process `pid`'s queue doorbell to the GPU of KFD id `doorbell_gpu`.
  void MoveQueue(uint32_t pid, uint64_t doorbell_gpu) {
    proc_.WriteFile(std::to_string(pid) + "/maps", Maps(doorbell_gpu));
  }

  // Writes process `pid`'s /proc/<pid>/stat with the start time `start_time`,
  // after a command name holding ") ", which the stat line does not escape.
  void WriteStartTime(uint32_t pid, uint64_t start_time) {
    proc_.WriteFile(std::to_string(pid) + "/stat",
                    std::to_string(pid) + " (app) x) S 1 1 1 0 -1 4194560 0 0 0 0 0 0 0 0 20 0 " +
                        "1 0 " + std::to_string(start_time) + " 0 0\n");
  }

  // Makes <proc>/<entry> a link to `target`, in place of what is there.
  void LinkEntry(const std::string& entry, const std::string& target) {
    std::filesystem::remove_all(proc_.root() + "/" + entry);
    std::filesystem::create_symlink(target, proc_.root() + "/" + entry);
  }

  // Makes process `pid` one whose open files a caller without CAP_DAC_OVERRIDE
  // may not read, as /proc does for one that fails the ptrace access check:
  // its fd directory lists, but neither stat nor readlink follows an entry,
  // and its maps cannot be opened.
  void DenyFdLinks(uint32_t pid) {
    Restrict(std::to_string(pid) + "/fd", 0444);
    Restrict(std::to_string(pid) + "/maps", 0);
  }

  // Makes process `pid`'s fd directory one that such a caller cannot open, as
  // /proc does for another user's process.
  void DenyFdDirectory(uint32_t pid) { Restrict(std::to_string(pid) + "/fd", 0); }

  // Makes process `pid` hold the stand-in for /dev/kfd as fd 3 through a link
  // that names a path outside /dev/, a symlink to it in this tree, as the fd
  // link of a device node outside /dev/ reads (one made with mknod elsewhere, or
  // a process's /dev seen from outside its chroot).
  void AddAliasedKfd(uint32_t pid) {
    const std::string alias = proc_.root() + "/kfd_alias";
    if (!std::filesystem::is_symlink(alias)) {
      std::filesystem::create_symlink(files_.kfd.path, alias);
    }
    std::filesystem::create_symlink(alias, proc_.root() + "/" + std::to_string(pid) + "/fd/3");
  }

  // The path of process `pid`'s fd entry `fd`.
  std::string FdPath(uint32_t pid, int fd) const {
    return proc_.root() + "/" + std::to_string(pid) + "/fd/" + std::to_string(fd);
  }

  // Gives process `pid` an fd whose link a caller without CAP_DAC_OVERRIDE can
  // read but whose stat fails with EACCES, as for a file of a FUSE file system
  // that the caller may not use.
  void AddUnstatableFd(uint32_t pid) {
    const std::string dir = std::to_string(pid);
    std::filesystem::create_directories(proc_.root() + "/" + dir + "/locked");
    std::filesystem::create_symlink(proc_.root() + "/devices",
                                    proc_.root() + "/" + dir + "/locked/file");
    std::filesystem::create_symlink(proc_.root() + "/" + dir + "/locked/file",
                                    proc_.root() + "/" + dir + "/fd/5");
    Restrict(dir + "/locked", 0);
  }

 private:
  void Restrict(const std::string& entry, mode_t mode) {
    const std::string path = proc_.root() + "/" + entry;
    ASSERT_EQ(chmod(path.c_str(), mode), 0) << path << ": " << strerror(errno);
    restricted_.push_back(path);
  }

  // A process's maps, with a queue doorbell of the GPU of KFD id `doorbell_gpu`
  // mapped from its /dev/kfd unless that id is 0.
  std::string Maps(uint64_t doorbell_gpu) const {
    std::string maps = "55d0c0000000-55d0c0001000 r-xp 00000000 08:02 131 /usr/bin/app\n";
    if (doorbell_gpu != 0) {
      const uint64_t offset = (uint64_t{3} << 62) | (doorbell_gpu << 46);
      char line[128];
      snprintf(line, sizeof(line),
               "7f0000000000-7f0000002000 rw-s %" PRIx64 " %02x:%02x %" PRIu64 " /dev/kfd\n",
               offset, files_.kfd.fs_major, files_.kfd.fs_minor, files_.kfd.inode);
      maps += line;
    }
    return maps;
  }

  GpuFiles files_;
  FakeSysfsTree proc_;
  FakeSysfsTree kfd_;
  FakeSysfsTree sysfs_;
  FakeSysfsTree topology_;  // no KFD nodes, so that no list reads the host's
  ScopedRocmSmiDevice rocm_device_;
  ScopedRocmSmiDevice other_rocm_device_;
  ScopedKfdNode kfd_node_;
  ScopedKfdNode other_kfd_node_;
  AMDSmiDrm drm_;
  AMDSmiGPUDevice gpu_device_;
  ScopedProcessorRegistration registration_;
  ScopedOverride<std::string> amdsmi_proc_root_;
  ScopedOverride<std::string> topology_root_;
  std::vector<std::string> restricted_;
  std::string missing_proc_;
};

// The processes of the mock namespace.
constexpr uint32_t kQueueAndNode = 4301;  // a queue on the GPU and its render node
constexpr uint32_t kNodeOnly = 4302;      // the GPU's render node, no queue
constexpr uint32_t kQueueOnly = 4303;     // a queue on the GPU, no render node
constexpr uint32_t kUnknownQueue = 4304;  // a queue on a GPU that is not here
constexpr uint32_t kKfdOnly = 4305;       // /dev/kfd and nothing else
constexpr uint32_t kNoKfd = 4306;         // the GPU's render node, but not /dev/kfd

// A reuse period long enough that no check of a test depends on timing.
constexpr int64_t kAMinuteMs = 60000;
// The kfd major once amdgpu is loaded again: no file a process holds has it.
constexpr uint32_t kReloadedKfdMajor = 511;

// Reuses a process's GPUs and the majors of /proc/devices, once read, for `ms`
// milliseconds while in scope.
class ScopedLocalReadsReuseMs {
 public:
  explicit ScopedLocalReadsReuseMs(int64_t ms) { amd::smi::SetLocalReadsReuseMsForTesting(ms); }
  ~ScopedLocalReadsReuseMs() { amd::smi::SetLocalReadsReuseMsForTesting(-1); }

  ScopedLocalReadsReuseMs(const ScopedLocalReadsReuseMs&) = delete;
  ScopedLocalReadsReuseMs& operator=(const ScopedLocalReadsReuseMs&) = delete;
};

// Longer than the half second for which the library reuses a read by default.
constexpr std::chrono::milliseconds kPastReuse{600};
// Two calls this close come well within that half second.
constexpr std::chrono::milliseconds kCloseCalls{250};

void AddProcesses(MockPidNamespace* ns) {
  ns->AddProcess(kQueueAndNode, true, Node::kThisGpu, kKfdGpuId, 1024);
  ns->AddProcess(kNodeOnly, true, Node::kThisGpu, 0, 2048);
  ns->AddProcess(kQueueOnly, true, Node::kNone, kKfdGpuId);
  ns->AddProcess(kUnknownQueue, true, Node::kNone, kUnknownKfdGpuId);
  ns->AddProcess(kKfdOnly, true, Node::kNone, 0);
  ns->AddProcess(kNoKfd, false, Node::kThisGpu, 0, 512);
}

TEST(GpuUnit, PidNamespaceKfdProcessesAreThoseHoldingDevKfd) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);

  uint32_t num_items = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
  std::vector<amdsmi_process_info_t> procs(num_items);
  ASSERT_EQ(amdsmi_get_gpu_compute_process_info(procs.data(), &num_items), AMDSMI_STATUS_SUCCESS);
  std::vector<uint32_t> pids;
  for (uint32_t i = 0; i < num_items; ++i) {
    pids.push_back(procs[i].process_id);
    // Not the 7 bytes in KFD's directory of the same PID, another process's.
    EXPECT_EQ(procs[i].vram_usage, kNotAvailable64);
    EXPECT_EQ(procs[i].sdma_usage, kNotAvailable64);
    EXPECT_EQ(procs[i].cu_occupancy, kNotAvailable32);
    EXPECT_EQ(procs[i].evicted_time, kNotAvailable32);
  }
  std::sort(pids.begin(), pids.end());
  EXPECT_EQ(pids,
            (std::vector<uint32_t>{kQueueAndNode, kNodeOnly, kQueueOnly, kUnknownQueue, kKfdOnly}));

  amdsmi_process_info_t info{};
  ASSERT_EQ(amdsmi_get_gpu_compute_process_info_by_pid(kQueueAndNode, &info),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(info.process_id, kQueueAndNode);
  EXPECT_EQ(info.vram_usage, kNotAvailable64);
  EXPECT_EQ(amdsmi_get_gpu_compute_process_info_by_pid(kNoKfd, &info), AMDSMI_STATUS_NOT_FOUND);
}

TEST(GpuUnit, PidNamespaceProcessGpusComeFromQueuesThenRenderNodes) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);

  // The GPU indices amdsmi_get_gpu_compute_process_gpus() reports for `pid`.
  auto gpus_of = [](uint32_t pid) {
    std::vector<uint32_t> indices(8);
    auto count = static_cast<uint32_t>(indices.size());
    EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(pid, indices.data(), &count),
              AMDSMI_STATUS_SUCCESS)
        << "pid " << pid;
    indices.resize(std::min<size_t>(count, indices.size()));
    return indices;
  };
  const std::vector<uint32_t> this_gpu{ns.index()};
  EXPECT_EQ(gpus_of(kQueueAndNode), this_gpu);
  EXPECT_EQ(gpus_of(kQueueOnly), this_gpu);
  EXPECT_EQ(gpus_of(kNodeOnly), this_gpu);
  // A queue GPU id that names no GPU here places a process nowhere.
  EXPECT_TRUE(gpus_of(kUnknownQueue).empty());
  EXPECT_TRUE(gpus_of(kKfdOnly).empty());
  EXPECT_TRUE(gpus_of(kNoKfd).empty());

  // The other GPU's render node places a process there; a queue on this GPU
  // outweighs it; a queue GPU id that names no GPU here does not.
  constexpr uint32_t kNodeThere = 4307;
  constexpr uint32_t kQueueHereNodeThere = 4308;
  constexpr uint32_t kUnknownQueueNodeHere = 4309;
  ns.AddProcess(kNodeThere, true, Node::kOtherGpu, 0);
  ns.AddProcess(kQueueHereNodeThere, true, Node::kOtherGpu, kKfdGpuId);
  ns.AddProcess(kUnknownQueueNodeHere, true, Node::kThisGpu, kUnknownKfdGpuId);
  EXPECT_EQ(gpus_of(kNodeThere), std::vector<uint32_t>{ns.other_index()});
  EXPECT_EQ(gpus_of(kQueueHereNodeThere), this_gpu);
  EXPECT_EQ(gpus_of(kUnknownQueueNodeHere), this_gpu);
}

TEST(GpuUnit, PidNamespaceProcessGpusReportTheErrorOfAFailedMapsRead) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  constexpr uint32_t kPid = 4320;
  ns.AddProcess(kPid, true, Node::kNone, kKfdGpuId);
  ns.BreakMaps(kPid);
  // The read's own error, a file error (EISDIR), not EIO (UNEXPECTED_SIZE).
  uint32_t count = 0;
  EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kPid, nullptr, &count), AMDSMI_STATUS_FILE_ERROR);
}

TEST(GpuUnit, PidNamespaceProcessGpusAreReadOncePerProcessForAWhile) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  constexpr uint32_t kPid = 4313;
  constexpr uint32_t kNoStartTime = 4314;
  ns.AddProcess(kPid, true, Node::kNone, kKfdGpuId);
  ns.WriteStartTime(kPid, 1000);
  ns.AddProcess(kNoStartTime, true, Node::kNone, kKfdGpuId);

  auto gpus_of = [](uint32_t pid) {
    std::vector<uint32_t> indices(8);
    auto count = static_cast<uint32_t>(indices.size());
    EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(pid, indices.data(), &count),
              AMDSMI_STATUS_SUCCESS)
        << "pid " << pid;
    indices.resize(std::min<size_t>(count, indices.size()));
    return indices;
  };
  const std::vector<uint32_t> this_gpu{ns.index()};
  const std::vector<uint32_t> other_gpu{ns.other_index()};
  {
    // Reads are reused for a minute here, so that no runner is too slow to
    // see a read reused.
    ScopedLocalReadsReuseMs reuse_period(kAMinuteMs);
    ASSERT_EQ(gpus_of(kPid), this_gpu);
    ASSERT_EQ(gpus_of(kNoStartTime), this_gpu);

    // Both queues move to the other GPU. The process with a start time keeps
    // the GPUs read a moment ago; the one without is read again.
    ns.MoveQueue(kPid, kOtherKfdGpuId);
    ns.MoveQueue(kNoStartTime, kOtherKfdGpuId);
    EXPECT_EQ(gpus_of(kPid), this_gpu);
    EXPECT_EQ(gpus_of(kNoStartTime), other_gpu);

    // A process of a later start time, which reuses the PID, is read again.
    ns.WriteStartTime(kPid, 2000);
    EXPECT_EQ(gpus_of(kPid), other_gpu);
  }
  // By default a read is reused for half a second. The test checks that
  // loosely: 0.6 s after the last read, the process is read again, and of two
  // calls within a quarter of a second, the second keeps the GPUs that the
  // first one read. Tried up to five times, until two calls come that close,
  // so that a slow runner rarely fails it.
  bool were_reads_close = false;
  for (int attempt = 0; attempt < 5 && !were_reads_close; ++attempt) {
    ns.MoveQueue(kPid, kKfdGpuId);
    std::this_thread::sleep_for(kPastReuse);
    const auto first_read = std::chrono::steady_clock::now();
    EXPECT_EQ(gpus_of(kPid), this_gpu);
    ns.MoveQueue(kPid, kOtherKfdGpuId);
    const std::vector<uint32_t> second_gpus = gpus_of(kPid);
    if (std::chrono::steady_clock::now() - first_read < kCloseCalls) {
      were_reads_close = true;
      EXPECT_EQ(second_gpus, this_gpu);
    }
  }
  EXPECT_TRUE(were_reads_close) << "No two reads came within a quarter of a second";
}

TEST(GpuUnit, PidNamespaceProcessGpusOfAProcessWithoutDevKfdAreReadAgain) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  constexpr uint32_t kPid = 4319;
  ns.AddProcess(kPid, false, Node::kThisGpu, 0);
  ns.WriteStartTime(kPid, 1000);
  // Reads are reused for a minute here, so that only the process's lack of
  // /dev/kfd can make the second call read it again.
  ScopedLocalReadsReuseMs reuse_period(kAMinuteMs);
  uint32_t count = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_gpus(kPid, nullptr, &count), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(count, 0U);
  // Once it opens /dev/kfd, the next call places it on the GPU whose render
  // node it holds, rather than reuse the read without /dev/kfd.
  ns.OpenKfd(kPid);
  ASSERT_EQ(amdsmi_get_gpu_compute_process_gpus(kPid, nullptr, &count), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(count, 1U);
}

TEST(GpuUnit, PidNamespaceListsFindTheGpuProcessesOnceKfdIsLoaded) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  // However long reads are reused, one that lists no kfd is not.
  ScopedLocalReadsReuseMs reuse_period(kAMinuteMs);
  // Until amdgpu loads, /proc/devices has no kfd, so no process uses a GPU.
  ns.WriteDevices(false);
  uint32_t num_items = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(num_items, 0U);
  uint32_t gpu_count = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(gpu_count, 0U);
  // Once it has loaded, the next calls find the processes: a lookup first, as
  // it reads /proc/devices again by itself, then a listing.
  ns.WriteDevices(true);
  ASSERT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(gpu_count, 1U);
  ASSERT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(num_items, 5U);
}

TEST(GpuUnit, PidNamespaceListsReadTheKfdMajorAgainForEachListing) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  // However long reads are reused, each listing reads /proc/devices again.
  ScopedLocalReadsReuseMs reuse_period(kAMinuteMs);
  uint32_t num_items = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(num_items, 5U);
  // amdgpu reloads and registers /dev/kfd under a major that no file the
  // processes hold has, so the next listing finds none of them.
  ASSERT_NE(files->kfd.major, kReloadedKfdMajor);
  ASSERT_NE(files->render_node.major, kReloadedKfdMajor);
  ASSERT_NE(files->other_render_node.major, kReloadedKfdMajor);
  ns.WriteDevicesWithKfdMajor(kReloadedKfdMajor);
  ASSERT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(num_items, 0U);
  // A lookup after it finds that the process holds no /dev/kfd either.
  uint32_t gpu_count = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(gpu_count, 0U);
}

TEST(GpuUnit, PidNamespaceLookupsReadTheKfdMajorAgainOnceTheReuseEnds) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  // A read is reused for a millisecond.
  ScopedLocalReadsReuseMs reuse_period(1);
  uint32_t gpu_count = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(gpu_count, 1U);
  // amdgpu reloads under another kfd major, and no listing reads /proc/devices
  // again. A lookup of the same process once that read is older than that
  // reads it again, so it finds that the process, which has a queue on the GPU,
  // holds no /dev/kfd.
  ASSERT_NE(files->kfd.major, kReloadedKfdMajor);
  ns.WriteDevicesWithKfdMajor(kReloadedKfdMajor);
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  ASSERT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(gpu_count, 0U);
}

TEST(GpuUnit, PidNamespaceLookupsReuseTheKfdMajorForAWhile) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  // Reads are reused for a minute, so that no check depends on timing.
  ScopedLocalReadsReuseMs reuse_period(kAMinuteMs);
  ASSERT_NE(files->kfd.major, kReloadedKfdMajor);
  // A namespace whose kfd has another major leaves its read behind, which the
  // lookups of a new /proc do not reuse.
  {
    MockPidNamespace old_ns(*files);
    AddProcesses(&old_ns);
    old_ns.WriteDevicesWithKfdMajor(kReloadedKfdMajor);
    uint32_t gpu_count = 0;
    ASSERT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(gpu_count, 0U);
  }
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  uint32_t gpu_count = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(gpu_count, 1U);
  // amdgpu reloads under another kfd major. The lookup of a process not read
  // before uses the majors that the first lookup read, so it finds the process
  // on its GPU.
  ns.WriteDevicesWithKfdMajor(kReloadedKfdMajor);
  ASSERT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueOnly, nullptr, &gpu_count),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(gpu_count, 1U);
  // A listing reads /proc/devices again and finds no process, and the lookup
  // of another process not read before uses that read: kNodeOnly holds
  // /dev/kfd and the GPU's render node, so only the new major leaves it no GPU.
  uint32_t num_items = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(num_items, 0U);
  ASSERT_EQ(amdsmi_get_gpu_compute_process_gpus(kNodeOnly, nullptr, &gpu_count),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(gpu_count, 0U);
}

TEST(GpuUnit, PidNamespaceLookupsReadAgainUntilAReadListsKfd) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  ScopedLocalReadsReuseMs reuse_period(kAMinuteMs);
  uint32_t gpu_count = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(gpu_count, 1U);
  // amdgpu unloads: a listing reads /proc/devices, finds no kfd, and keeps no
  // majors, and neither does the lookup after it.
  ns.WriteDevices(false);
  uint32_t num_items = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(num_items, 0U);
  ASSERT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(gpu_count, 0U);
  // amdgpu loads again: within the minute, the next lookup reads /proc/devices
  // again, as no read since the first has listed kfd.
  ns.WriteDevices(true);
  ASSERT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(gpu_count, 1U);
}

TEST(GpuUnit, PidNamespaceLookupsDropTheKfdMajorAfterAFailedRead) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  ScopedLocalReadsReuseMs reuse_period(kAMinuteMs);
  uint32_t gpu_count = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(gpu_count, 1U);
  // /proc/devices still opens but can no longer be read. A listing fails to
  // read it, and the lookup after it reads it again and fails too, rather than
  // reuse the majors of the first read.
  ns.BreakDevices();
  uint32_t num_items = 0;
  EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_FILE_ERROR);
  EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueOnly, nullptr, &gpu_count),
            AMDSMI_STATUS_FILE_ERROR);
}

TEST(GpuUnit, PidNamespaceLookupsReuseTheKfdMajorOnlyWhileProcDevicesOpens) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  ScopedLocalReadsReuseMs reuse_period(kAMinuteMs);
  uint32_t gpu_count = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(gpu_count, 1U);
  // /proc/devices goes, as where /proc is unmounted: the next lookup fails as a
  // read of it would, rather than reuse the majors.
  ns.RemoveDevices();
  EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueOnly, nullptr, &gpu_count),
            AMDSMI_STATUS_NOT_SUPPORTED);
  // It comes back and is read again. amdgpu then reloads under another kfd
  // major: a caller who may read /proc/devices reuses the last read, so it
  // still finds kNodeOnly's GPU, where a read would find none. One who may not
  // gets NO_PERM, rather than the majors read for another. Root, whose
  // CAP_DAC_OVERRIDE ignores the modes, reads as user nobody.
  ns.WriteDevices(true);
  ASSERT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueOnly, nullptr, &gpu_count),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(gpu_count, 1U);
  ASSERT_NE(files->kfd.major, kReloadedKfdMajor);
  ns.WriteDevicesWithKfdMajor(kReloadedKfdMajor);
  auto look_up = [](amdsmi_status_t expected) {
    return [expected] {
      uint32_t count = 0;
      EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kNodeOnly, nullptr, &count), expected);
      if (expected == AMDSMI_STATUS_SUCCESS) {
        EXPECT_EQ(count, 1U);
      }
      return AMDSMI_STATUS_SUCCESS;
    };
  };
  EXPECT_EQ(amd::smi::testing::RunAsUnprivilegedUser(look_up(AMDSMI_STATUS_SUCCESS)),
            AMDSMI_STATUS_SUCCESS);
  ASSERT_NO_FATAL_FAILURE(ns.DenyDevices());
  EXPECT_EQ(amd::smi::testing::RunAsUnprivilegedUser(look_up(AMDSMI_STATUS_NO_PERM)),
            AMDSMI_STATUS_SUCCESS);
}

TEST(GpuUnit, PidNamespaceProcessGpusAreReusedOnlyWhileProcDevicesOpens) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  // kQueueAndNode's GPUs, once read, are reused for a minute.
  ns.WriteStartTime(kQueueAndNode, 1000);
  ScopedLocalReadsReuseMs reuse_period(kAMinuteMs);
  uint32_t gpu_count = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(gpu_count, 1U);
  // A caller who may read the process and /proc/devices reuses that read: its
  // maps, broken since, would fail a read with FILE_ERROR. One who may not
  // open /proc/devices, which the read used, gets NO_PERM, as a read would
  // give, rather than the GPUs read for another. Root, whose CAP_DAC_OVERRIDE
  // ignores the modes, reads as user nobody.
  ns.BreakMaps(kQueueAndNode);
  auto look_up = [](amdsmi_status_t expected) {
    return [expected] {
      uint32_t count = 0;
      EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &count), expected);
      if (expected == AMDSMI_STATUS_SUCCESS) {
        EXPECT_EQ(count, 1U);
      }
      return AMDSMI_STATUS_SUCCESS;
    };
  };
  EXPECT_EQ(amd::smi::testing::RunAsUnprivilegedUser(look_up(AMDSMI_STATUS_SUCCESS)),
            AMDSMI_STATUS_SUCCESS);
  ASSERT_NO_FATAL_FAILURE(ns.DenyDevices());
  EXPECT_EQ(amd::smi::testing::RunAsUnprivilegedUser(look_up(AMDSMI_STATUS_NO_PERM)),
            AMDSMI_STATUS_SUCCESS);
}

TEST(GpuUnit, PidNamespaceCallsOnTwoThreadsShareTheirReads) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  // Without the locks on the majors of /proc/devices and on the reused GPUs of
  // processes, this test can still pass: a TSAN build reports the races
  // (-fsanitize=thread in the compiler and linker flags, run under setarch
  // $(uname -m) -R). Both threads look up kQueueAndNode, whose GPUs are reused
  // once read; one also lists, and the other looks up kNodeOnly, which has no
  // start time, so each lookup of kNodeOnly uses the majors. With no reuse,
  // every call reads the majors again and keeps them, and each lookup of
  // kQueueAndNode keeps its GPUs, so the threads replace the majors and the
  // GPUs at the same time; with a reuse of a millisecond, a lookup can also
  // reuse what the other thread kept, as that thread replaces it; with a reuse
  // of a minute, lookups reuse the majors and the GPUs while the listings
  // replace the majors. No check below depends on whether a call reused a read.
  ns.WriteStartTime(kQueueAndNode, 1000);
  constexpr int kCallsPerThread = 50;
  for (const int64_t reuse_ms : {int64_t{0}, int64_t{1}, kAMinuteMs}) {
    ScopedLocalReadsReuseMs reuse_period(reuse_ms);
    std::atomic<bool> is_started{false};
    std::atomic<int> failures{0};
    auto gpus_of = [&](uint32_t pid) {
      uint32_t gpu_count = 0;
      if (amdsmi_get_gpu_compute_process_gpus(pid, nullptr, &gpu_count) != AMDSMI_STATUS_SUCCESS ||
          gpu_count != 1) {
        ++failures;
      }
    };
    auto list = [&] {
      while (!is_started.load()) {
        std::this_thread::yield();
      }
      for (int i = 0; i < kCallsPerThread; ++i) {
        uint32_t num_items = 0;
        if (amdsmi_get_gpu_compute_process_info(nullptr, &num_items) != AMDSMI_STATUS_SUCCESS ||
            num_items != 5) {
          ++failures;
        }
        gpus_of(kQueueAndNode);
      }
    };
    auto look_up = [&] {
      while (!is_started.load()) {
        std::this_thread::yield();
      }
      for (int i = 0; i < kCallsPerThread; ++i) {
        gpus_of(kQueueAndNode);
        gpus_of(kNodeOnly);
      }
    };
    std::thread lister(list);
    std::thread looker(look_up);
    is_started = true;
    lister.join();
    looker.join();
    EXPECT_EQ(failures.load(), 0) << "with a reuse of " << reuse_ms << " ms";
  }
}

TEST(GpuUnit, PidNamespaceLookupsFailLikeTheListingOnceProcDevicesIsGone) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  // However long reads are reused, a lookup does not reuse one once the file
  // is gone.
  ScopedLocalReadsReuseMs reuse_period(kAMinuteMs);
  uint32_t num_items = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(num_items, 5U);
  // /proc/devices goes away after a listing read it: the next listing fails, and
  // so do the lookups after it, rather than use what the earlier read found.
  ns.RemoveDevices();
  EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_NOT_SUPPORTED);
  uint32_t gpu_count = 0;
  EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
            AMDSMI_STATUS_NOT_SUPPORTED);
  amdsmi_process_info_t info{};
  EXPECT_EQ(amdsmi_get_gpu_compute_process_info_by_pid(kQueueAndNode, &info),
            AMDSMI_STATUS_NOT_SUPPORTED);
}

TEST(GpuUnit, PidNamespaceListsFailWithoutProc) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  ns.UnmountProc();
  WaitOutProcessListCache();
  // Rather than find no process, as where KFD is not loaded.
  uint32_t num_items = 0;
  EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_NOT_SUPPORTED);
  uint32_t num_processes = 8;
  amdsmi_proc_info_t list[8] = {};
  EXPECT_EQ(amdsmi_get_gpu_process_list(ns.handle(), &num_processes, list),
            AMDSMI_STATUS_NOT_SUPPORTED);
}

TEST(GpuUnit, PidNamespaceCallsFailWhereProcDevicesCannotBeRead) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  // The processes are there, but which device is /dev/kfd is not.
  ns.RemoveDevices();
  WaitOutProcessListCache();
  uint32_t num_items = 0;
  EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_NOT_SUPPORTED);
  uint32_t num_processes = 8;
  amdsmi_proc_info_t list[8] = {};
  EXPECT_EQ(amdsmi_get_gpu_process_list(ns.handle(), &num_processes, list),
            AMDSMI_STATUS_NOT_SUPPORTED);
  uint32_t gpu_count = 0;
  EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
            AMDSMI_STATUS_NOT_SUPPORTED);
  amdsmi_process_info_t info{};
  EXPECT_EQ(amdsmi_get_gpu_compute_process_info_by_pid(kQueueAndNode, &info),
            AMDSMI_STATUS_NOT_SUPPORTED);
}

TEST(GpuUnit, PidNamespaceListsReportAFailedReadOfProcDevices) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  // /proc/devices opens but cannot be read: the lists report the read's error
  // (EISDIR), rather than find no kfd line and so no process.
  ns.BreakDevices();
  WaitOutProcessListCache();
  uint32_t num_items = 0;
  EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_FILE_ERROR);
  uint32_t num_processes = 8;
  amdsmi_proc_info_t list[8] = {};
  EXPECT_EQ(amdsmi_get_gpu_process_list(ns.handle(), &num_processes, list),
            AMDSMI_STATUS_FILE_ERROR);
}

TEST(GpuUnit, PidNamespaceCallsFailWhereTheCallerMayNotReadProcDevices) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  // Each call reads /proc/devices, so that this test does not rest on the
  // check a reuse makes first, which the tests of the reuse cover.
  ScopedLocalReadsReuseMs reuse_period(0);
  // While the caller may read it, the calls find the processes.
  auto count_processes = [&] {
    uint32_t num_items = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(num_items, 5U);
    uint32_t num_processes = 8;
    amdsmi_proc_info_t list[8] = {};
    EXPECT_EQ(amdsmi_get_gpu_process_list(ns.handle(), &num_processes, list),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(num_processes, 3U);
    uint32_t gpu_count = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(gpu_count, 1U);
    amdsmi_process_info_t info{};
    EXPECT_EQ(amdsmi_get_gpu_compute_process_info_by_pid(kQueueAndNode, &info),
              AMDSMI_STATUS_SUCCESS);
    return AMDSMI_STATUS_SUCCESS;
  };
  ASSERT_EQ(amd::smi::testing::RunAsUnprivilegedUser(count_processes), AMDSMI_STATUS_SUCCESS);
  ASSERT_NO_FATAL_FAILURE(ns.DenyDevices());
  WaitOutProcessListCache();

  // The calls report that the caller may not read /proc/devices, rather than
  // that the calls are not supported. Root, whose CAP_DAC_OVERRIDE ignores the
  // modes, reads as user nobody.
  auto read_lists = [&] {
    uint32_t num_items = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_NO_PERM);
    uint32_t num_processes = 8;
    amdsmi_proc_info_t list[8] = {};
    EXPECT_EQ(amdsmi_get_gpu_process_list(ns.handle(), &num_processes, list),
              AMDSMI_STATUS_NO_PERM);
    uint32_t gpu_count = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
              AMDSMI_STATUS_NO_PERM);
    amdsmi_process_info_t info{};
    EXPECT_EQ(amdsmi_get_gpu_compute_process_info_by_pid(kQueueAndNode, &info),
              AMDSMI_STATUS_NO_PERM);
    return AMDSMI_STATUS_SUCCESS;
  };
  EXPECT_EQ(amd::smi::testing::RunAsUnprivilegedUser(read_lists), AMDSMI_STATUS_SUCCESS);
}

TEST(GpuUnit, PidNamespaceListsFailWhereTheCallerMayNotListProc) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  // While the caller may list /proc, the lists find the processes.
  auto count_processes = [&] {
    uint32_t num_items = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(num_items, 5U);
    uint32_t num_processes = 8;
    amdsmi_proc_info_t list[8] = {};
    EXPECT_EQ(amdsmi_get_gpu_process_list(ns.handle(), &num_processes, list),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(num_processes, 3U);
    return AMDSMI_STATUS_SUCCESS;
  };
  ASSERT_EQ(amd::smi::testing::RunAsUnprivilegedUser(count_processes), AMDSMI_STATUS_SUCCESS);
  ASSERT_NO_FATAL_FAILURE(ns.DenyProcListing());
  WaitOutProcessListCache();

  // The caller may read /proc/devices but not list /proc: the lists report
  // that, rather than find no process. Root, whose CAP_DAC_OVERRIDE ignores the
  // modes, reads as user nobody.
  auto read_lists = [&] {
    uint32_t num_items = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_NO_PERM);
    uint32_t num_processes = 8;
    amdsmi_proc_info_t list[8] = {};
    EXPECT_EQ(amdsmi_get_gpu_process_list(ns.handle(), &num_processes, list),
              AMDSMI_STATUS_NO_PERM);
    return AMDSMI_STATUS_SUCCESS;
  };
  EXPECT_EQ(amd::smi::testing::RunAsUnprivilegedUser(read_lists), AMDSMI_STATUS_SUCCESS);
}

TEST(GpuUnit, PidNamespaceProcessListsHoldTheGpuProcesses) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  WaitOutProcessListCache();

  uint32_t num_processes = 8;
  amdsmi_proc_info_t list[8] = {};
  ASSERT_EQ(amdsmi_get_gpu_process_list(ns.handle(), &num_processes, list), AMDSMI_STATUS_SUCCESS);
  std::map<uint32_t, amdsmi_proc_info_t> listed;
  for (uint32_t i = 0; i < num_processes; ++i) {
    listed[list[i].pid] = list[i];
  }
  ASSERT_EQ(listed.size(), 3U);
  ASSERT_EQ(listed.count(kQueueAndNode), 1U);
  ASSERT_EQ(listed.count(kNodeOnly), 1U);
  ASSERT_EQ(listed.count(kQueueOnly), 1U);
  constexpr uint64_t kVram = 1024 * 1024;
  constexpr uint64_t kNodeOnlyVram = 2 * 1024 * 1024;
  constexpr uint64_t kGtt = 2 * 1024 * 1024;
  constexpr uint64_t kCpu = 3 * 1024;
  const amdsmi_proc_info_t& with_queue = listed[kQueueAndNode];
  EXPECT_STREQ(with_queue.name, "/usr/bin/fake_namespace_app");
  EXPECT_EQ(with_queue.memory_usage.vram_mem, kVram);
  EXPECT_EQ(with_queue.memory_usage.gtt_mem, kGtt);
  EXPECT_EQ(with_queue.memory_usage.cpu_mem, kCpu);
  EXPECT_EQ(with_queue.mem, kVram + kGtt + kCpu);
  EXPECT_EQ(with_queue.cu_occupancy, kNotAvailable32);
  EXPECT_EQ(with_queue.evicted_time, kNotAvailable32);
  EXPECT_EQ(with_queue.sdma_usage, kNotAvailable64);
  EXPECT_EQ(listed[kNodeOnly].mem, kNodeOnlyVram + kGtt + kCpu);
  // Without the render node it has no DRM client, so no memory to report.
  EXPECT_EQ(listed[kQueueOnly].mem, 0U);

  amdsmi_processor_handle handle = ns.handle();
  uint32_t num_pids = 8;
  amdsmi_proc_info_by_pid_t merged[8] = {};
  ASSERT_EQ(amdsmi_get_gpu_process_list_by_pid(&handle, 1, merged, &num_pids),
            AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(num_pids, 3U);
  for (uint32_t i = 0; i < num_pids; ++i) {
    ASSERT_EQ(listed.count(merged[i].pid), 1U) << "pid " << merged[i].pid;
    ASSERT_EQ(merged[i].num_gpus, 1U);
    EXPECT_EQ(merged[i].gpus[0].gpu_index, ns.index());
    EXPECT_EQ(merged[i].gpus[0].mem, listed[merged[i].pid].mem);
  }
}

// A link that open() fails with EPERM, as /proc mounted with hidepid=noaccess
// does for another user's process: this process's /proc/self/map_files entry
// for a page it maps from a file, which only a caller with CAP_SYS_ADMIN or
// CAP_CHECKPOINT_RESTORE may follow.
class EpermLink {
 public:
  EpermLink() : file_(tmpfile()), page_size_(static_cast<size_t>(sysconf(_SC_PAGESIZE))) {
    if (file_ == nullptr || ftruncate(fileno(file_), static_cast<off_t>(page_size_)) != 0) {
      return;
    }
    page_ = mmap(nullptr, page_size_, PROT_READ, MAP_SHARED, fileno(file_), 0);
    if (page_ == MAP_FAILED) {
      return;
    }
    const auto start = reinterpret_cast<uintptr_t>(page_);
    char path[64];
    snprintf(path, sizeof(path), "/proc/self/map_files/%" PRIxPTR "-%" PRIxPTR, start,
             start + page_size_);
    path_ = path;
  }
  ~EpermLink() {
    if (page_ != MAP_FAILED) {
      munmap(page_, page_size_);
    }
    if (file_ != nullptr) {
      fclose(file_);
    }
  }

  EpermLink(const EpermLink&) = delete;
  EpermLink& operator=(const EpermLink&) = delete;

  // Empty if the page could not be mapped.
  const std::string& path() const { return path_; }

  // Whether open() of the link fails with EPERM for this caller.
  bool DeniesThisCaller() const {
    const int fd = open(path_.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd >= 0) {
      close(fd);
    }
    return fd < 0 && errno == EPERM;
  }

 private:
  FILE* file_;
  size_t page_size_;
  void* page_ = MAP_FAILED;
  std::string path_;
};

TEST(GpuUnit, PidNamespaceListsLeaveOutAProcessThatHidepidDenies) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  EpermLink denied;
  ASSERT_FALSE(denied.path().empty()) << "Mapping a page of a temporary file failed";
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  // Opening /proc/<pid> fails with EPERM for the first process, opening its fd
  // directory for the second, and opening its maps for the third, which has
  // /dev/kfd open and a queue on the GPU.
  constexpr uint32_t kDenied = 4310;
  constexpr uint32_t kFdDenied = 4311;
  constexpr uint32_t kMapsDenied = 4312;
  ns.LinkEntry(std::to_string(kDenied), denied.path());
  ns.AddProcess(kFdDenied, true, Node::kThisGpu, kKfdGpuId);
  ns.LinkEntry(std::to_string(kFdDenied) + "/fd", denied.path());
  ns.AddProcess(kMapsDenied, true, Node::kNone, kKfdGpuId);
  ns.LinkEntry(std::to_string(kMapsDenied) + "/maps", denied.path());
  WaitOutProcessListCache();

  // A caller with CAP_SYS_ADMIN or CAP_CHECKPOINT_RESTORE, such as root, may
  // open the link, so the lists are read as an unprivileged user.
  // NOT_SUPPORTED stands for a caller the link does not deny.
  auto read_lists = [&] {
    if (!denied.DeniesThisCaller()) {
      return AMDSMI_STATUS_NOT_SUPPORTED;
    }
    // The lists leave out the first two rather than fail. The third is a KFD
    // process, and with its queues unreadable and no render node open, no GPU
    // lists it.
    uint32_t num_items = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(num_items, 6U);
    uint32_t num_processes = 8;
    amdsmi_proc_info_t list[8] = {};
    EXPECT_EQ(amdsmi_get_gpu_process_list(ns.handle(), &num_processes, list),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(num_processes, 3U);
    // A lookup of each reports that the caller may not read it.
    for (const uint32_t pid : {kDenied, kFdDenied, kMapsDenied}) {
      uint32_t gpu_count = 0;
      EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(pid, nullptr, &gpu_count),
                AMDSMI_STATUS_NO_PERM)
          << "pid " << pid;
    }
    amdsmi_process_info_t info{};
    EXPECT_EQ(amdsmi_get_gpu_compute_process_info_by_pid(kDenied, &info), AMDSMI_STATUS_NO_PERM);
    return AMDSMI_STATUS_SUCCESS;
  };
  const amdsmi_status_t status = amd::smi::testing::RunAsUnprivilegedUser(read_lists);
  if (status == AMDSMI_STATUS_NOT_SUPPORTED) {
    GTEST_SKIP() << "Opening a /proc/self/map_files link does not fail with EPERM for an "
                    "unprivileged caller";
  }
  EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS);
}

TEST(GpuUnit, PidNamespaceCallsReportAProcessWhoseFdsTheCallerMayNotRead) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  // The caller may not read which files the first process's fds are. Only one
  // fd of the second, which has a queue on the GPU, cannot be stat'ed.
  constexpr uint32_t kFdsDenied = 4315;
  constexpr uint32_t kOneFdDenied = 4316;
  ns.AddProcess(kFdsDenied, true, Node::kThisGpu, kKfdGpuId);
  ASSERT_NO_FATAL_FAILURE(ns.DenyFdLinks(kFdsDenied));
  ns.AddProcess(kOneFdDenied, true, Node::kNone, kKfdGpuId);
  ASSERT_NO_FATAL_FAILURE(ns.AddUnstatableFd(kOneFdDenied));
  WaitOutProcessListCache();

  // Root, whose CAP_DAC_OVERRIDE ignores the modes, reads as user nobody.
  auto read_lists = [&] {
    // The lists leave out the first process rather than fail, and hold the
    // second.
    uint32_t num_items = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(num_items, 6U);
    uint32_t num_processes = 8;
    amdsmi_proc_info_t list[8] = {};
    EXPECT_EQ(amdsmi_get_gpu_process_list(ns.handle(), &num_processes, list),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(num_processes, 4U);
    for (uint32_t i = 0; i < std::min<uint32_t>(num_processes, 8); ++i) {
      EXPECT_NE(list[i].pid, kFdsDenied);
    }
    // A lookup of the first reports that the caller may not read it, rather
    // than that it uses no GPU.
    uint32_t gpu_count = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kFdsDenied, nullptr, &gpu_count),
              AMDSMI_STATUS_NO_PERM);
    amdsmi_process_info_t info{};
    EXPECT_EQ(amdsmi_get_gpu_compute_process_info_by_pid(kFdsDenied, &info), AMDSMI_STATUS_NO_PERM);
    gpu_count = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kOneFdDenied, nullptr, &gpu_count),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(gpu_count, 1U);
    return AMDSMI_STATUS_SUCCESS;
  };
  EXPECT_EQ(amd::smi::testing::RunAsUnprivilegedUser(read_lists), AMDSMI_STATUS_SUCCESS);
}

TEST(GpuUnit, PidNamespaceProcessGpusReadForOneCallerAreNotReusedForOneWhoMayNotRead) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  constexpr uint32_t kLinksDenied = 4317;
  constexpr uint32_t kDirectoryDenied = 4318;
  // Reads are reused for a minute here, so that every call below would reuse
  // the first reads if it were allowed to.
  ScopedLocalReadsReuseMs reuse_period(kAMinuteMs);
  for (const uint32_t pid : {kLinksDenied, kDirectoryDenied}) {
    ns.AddProcess(pid, true, Node::kNone, kKfdGpuId);
    ns.WriteStartTime(pid, 1000);
    std::vector<uint32_t> indices(8);
    auto count = static_cast<uint32_t>(indices.size());
    ASSERT_EQ(amdsmi_get_gpu_compute_process_gpus(pid, indices.data(), &count),
              AMDSMI_STATUS_SUCCESS);
    ASSERT_EQ(count, 1U);
  }
  // As a forked child that drops root would, a caller who may not read the
  // processes asks for their GPUs again.
  ASSERT_NO_FATAL_FAILURE(ns.DenyFdLinks(kLinksDenied));
  ASSERT_NO_FATAL_FAILURE(ns.DenyFdDirectory(kDirectoryDenied));
  auto read_gpus = [&] {
    for (const uint32_t pid : {kLinksDenied, kDirectoryDenied}) {
      uint32_t count = 0;
      EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(pid, nullptr, &count), AMDSMI_STATUS_NO_PERM)
          << "pid " << pid;
    }
    return AMDSMI_STATUS_SUCCESS;
  };
  EXPECT_EQ(amd::smi::testing::RunAsUnprivilegedUser(read_gpus), AMDSMI_STATUS_SUCCESS);
}

// RunWithCallsRefused() with RefuseStatCalls(err, refused).
amdsmi_status_t RunWithStatCallsRefused(int err, Refused refused,
                                        const std::function<amdsmi_status_t()>& fn) {
  return RunWithCallsRefused([&] { return RefuseStatCalls(err, refused); }, fn);
}

TEST(GpuUnit, PidNamespaceListsFindTheGpuProcessesWhereStatxIsRefused) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  WaitOutProcessListCache();

  auto read_lists = [&](int err) {
    // statx() itself fails, so the lists below come through the other call.
    struct statx stx{};
    const long statx_ret = syscall(__NR_statx, AT_FDCWD, "/dev/null", 0, STATX_TYPE, &stx);
    const int statx_errno = errno;
    EXPECT_EQ(statx_ret, -1);
    EXPECT_EQ(statx_errno, err);
    // The same lists as where statx() is allowed.
    uint32_t num_items = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(num_items, 5U);
    uint32_t num_processes = 8;
    amdsmi_proc_info_t list[8] = {};
    EXPECT_EQ(amdsmi_get_gpu_process_list(ns.handle(), &num_processes, list),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(num_processes, 3U);
    uint32_t gpu_count = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(gpu_count, 1U);
    return AMDSMI_STATUS_SUCCESS;
  };
  // EPERM, as a seccomp profile refuses it; ENOSYS, as a kernel without it,
  // which glibc's fallback turns into EINVAL for the library's flags.
  for (const int err : {EPERM, ENOSYS}) {
    const amdsmi_status_t status =
        RunWithStatCallsRefused(err, Refused::kStatx, [&] { return read_lists(err); });
    if (status == AMDSMI_STATUS_NOT_SUPPORTED) {
      GTEST_SKIP() << "A seccomp filter cannot be set";
    }
    EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS) << "statx() refused with " << strerror(err);
  }
}

TEST(GpuUnit, PidNamespaceCallsFailWhereStatxAndFstatatAreRefused) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  WaitOutProcessListCache();

  // With both statx() and fstatat() refused, no fd of any process can be told
  // apart, so the calls fail rather than find no process on a GPU.
  auto read_lists = [&](int err) {
    // fstatat() of a path is refused too; fstat(), which opendir() makes, is
    // not.
    struct stat st{};
    const int path_rc = fstatat(AT_FDCWD, "/dev/null", &st, 0);
    const int path_errno = errno;
    EXPECT_EQ(path_rc, -1);
    EXPECT_EQ(path_errno, err);
    const int null_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
    EXPECT_EQ(fstat(null_fd, &st), 0);
    close(null_fd);
    uint32_t num_items = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items),
              AMDSMI_STATUS_NOT_SUPPORTED);
    uint32_t num_processes = 8;
    amdsmi_proc_info_t list[8] = {};
    EXPECT_EQ(amdsmi_get_gpu_process_list(ns.handle(), &num_processes, list),
              AMDSMI_STATUS_NOT_SUPPORTED);
    uint32_t gpu_count = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
              AMDSMI_STATUS_NOT_SUPPORTED);
    amdsmi_process_info_t info{};
    EXPECT_EQ(amdsmi_get_gpu_compute_process_info_by_pid(kQueueAndNode, &info),
              AMDSMI_STATUS_NOT_SUPPORTED);
    return AMDSMI_STATUS_SUCCESS;
  };
  for (const int err : {EPERM, ENOSYS}) {
    const amdsmi_status_t status =
        RunWithStatCallsRefused(err, Refused::kStatxAndFstatat, [&] { return read_lists(err); });
    if (status == AMDSMI_STATUS_NOT_SUPPORTED) {
      GTEST_SKIP() << "A seccomp filter cannot be set";
    }
    EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS) << "Both calls refused with " << strerror(err);
  }
}

TEST(GpuUnit, PidNamespaceListsSkipFdsWhoseFilesAloneRefuseTheStatCalls) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  WaitOutProcessListCache();

  // Both calls are refused for the processes' fds but not for /proc, as by a
  // file system that refuses them for its own files. The library takes such an
  // fd for one that is not /dev/kfd, whose file system does not refuse them, so
  // here no process uses a GPU, rather than the calls fail. So it does where
  // statx() is refused for /proc too, as by a profile that predates statx():
  // fstatat() of /proc still works there.
  auto read_lists = [&](int err) {
    // Refused through a directory fd, not from the working directory.
    struct stat st{};
    EXPECT_EQ(stat("/dev/null", &st), 0);
    const int dev_fd = open("/dev", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    const int fd_rc = fstatat(dev_fd, "null", &st, 0);
    const int fd_errno = errno;
    EXPECT_EQ(fd_rc, -1);
    EXPECT_EQ(fd_errno, err);
    close(dev_fd);
    uint32_t num_items = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(num_items, 0U);
    uint32_t num_processes = 8;
    amdsmi_proc_info_t list[8] = {};
    EXPECT_EQ(amdsmi_get_gpu_process_list(ns.handle(), &num_processes, list),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(num_processes, 0U);
    uint32_t gpu_count = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(gpu_count, 0U);
    amdsmi_process_info_t info{};
    EXPECT_EQ(amdsmi_get_gpu_compute_process_info_by_pid(kQueueAndNode, &info),
              AMDSMI_STATUS_NOT_FOUND);
    return AMDSMI_STATUS_SUCCESS;
  };
  for (const Refused refused :
       {Refused::kStatxAndFstatatOfFds, Refused::kStatxAnywhereAndFstatatOfFds}) {
    for (const int err : {EPERM, ENOSYS}) {
      const amdsmi_status_t status =
          RunWithStatCallsRefused(err, refused, [&] { return read_lists(err); });
      if (status == AMDSMI_STATUS_NOT_SUPPORTED) {
        GTEST_SKIP() << "A seccomp filter cannot be set";
      }
      EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS)
          << "Both calls refused with " << strerror(err) << ", statx() of /proc "
          << (refused == Refused::kStatxAndFstatatOfFds ? "allowed" : "refused");
    }
  }
}

// A process whose fd directory is gone, as once it has exited, is left out of
// the listing; the open that failed for it is not taken for a failed read of
// /proc.
TEST(GpuUnit, PidNamespaceListsLeaveOutAProcessWhoseFdDirectoryIsGone) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  constexpr uint32_t kGone = 4336;
  ns.AddProcess(kGone, true, Node::kNone, kKfdGpuId);
  uint32_t num_items = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(num_items, 1U) << "listed while its fd directory is there";
  std::filesystem::remove_all(std::filesystem::path(ns.FdPath(kGone, 0)).parent_path());
  num_items = 1;
  EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(num_items, 0U);
}

// Where statx() is refused, fstatat() can wait on the file system of the file it
// stats, so the library stats only fds whose link names a path under /dev/: a
// process that holds /dev/kfd through another path is found by no call there.
// Each call finds it where statx() is allowed, and where statx() is refused
// but readlinkat() fails too, with an error other than ENOENT or EACCES, as
// fstatat() then decides.
TEST(GpuUnit, PidNamespaceListsStatOnlyFdsUnderDevWhereStatxIsRefused) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  constexpr uint32_t kUnderDev = 4322;
  constexpr uint32_t kAliased = 4323;
  ns.AddProcess(kUnderDev, true, Node::kNone, kKfdGpuId);
  ns.AddProcess(kAliased, false, Node::kThisGpu, 0);
  ns.AddAliasedKfd(kAliased);
  ScopedLocalReadsReuseMs reuse_period(0);
  // Expects every call to find kAliased, by its render node on this GPU, or
  // none to.
  auto expect_aliased_found = [&](bool found) {
    uint32_t num_items = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(num_items, found ? 2U : 1U);
    amdsmi_process_info_t info{};
    EXPECT_EQ(amdsmi_get_gpu_compute_process_info_by_pid(kAliased, &info),
              found ? AMDSMI_STATUS_SUCCESS : AMDSMI_STATUS_NOT_FOUND);
    uint32_t gpu_count = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kAliased, nullptr, &gpu_count),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(gpu_count, found ? 1U : 0U);
    WaitOutProcessListCache();
    uint32_t num_processes = 8;
    amdsmi_proc_info_t list[8] = {};
    EXPECT_EQ(amdsmi_get_gpu_process_list(ns.handle(), &num_processes, list),
              AMDSMI_STATUS_SUCCESS);
    std::vector<uint32_t> pids;
    for (uint32_t i = 0; i < std::min<uint32_t>(num_processes, 8); ++i) {
      pids.push_back(list[i].pid);
    }
    std::sort(pids.begin(), pids.end());
    const std::vector<uint32_t> expected =
        found ? std::vector<uint32_t>{kUnderDev, kAliased} : std::vector<uint32_t>{kUnderDev};
    EXPECT_EQ(pids, expected);
  };
  // statx() reaches the device through the other path.
  expect_aliased_found(true);
  for (const int err : {EPERM, ENOSYS}) {
    const amdsmi_status_t status = RunWithStatCallsRefused(err, Refused::kStatx, [&] {
      expect_aliased_found(false);
      return AMDSMI_STATUS_SUCCESS;
    });
    if (status == AMDSMI_STATUS_NOT_SUPPORTED) {
      GTEST_SKIP() << "A seccomp filter cannot be set";
    }
    EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS) << "statx() refused with " << strerror(err);
  }
  const amdsmi_status_t status = RunWithCallsRefused(
      [] {
        return RefuseStatCalls(EPERM, Refused::kStatx) && RefuseCalls({__NR_readlinkat}, EPERM);
      },
      [&] {
        char target[1];
        const ssize_t len = readlinkat(AT_FDCWD, "/proc/self/exe", target, sizeof(target));
        const int link_errno = errno;
        EXPECT_EQ(len, -1);
        EXPECT_EQ(link_errno, EPERM);
        expect_aliased_found(true);
        return AMDSMI_STATUS_SUCCESS;
      });
  EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS) << "statx() and readlinkat() refused";
}

// With both statx() and fstatat() refused, a process none of whose fds links
// under /dev/ holds no /dev/kfd by the links alone, as where only statx() is
// refused, so the calls find none rather than fail.
TEST(GpuUnit, PidNamespaceCallsFindNoKfdWithoutFdsUnderDevWhereStatxAndFstatatAreRefused) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  constexpr uint32_t kNoDevFds = 4324;
  constexpr uint32_t kAliased = 4323;
  ns.AddProcess(kNoDevFds, false, Node::kNone, 0);
  ns.AddProcess(kAliased, false, Node::kNone, 0);
  ns.AddAliasedKfd(kAliased);
  for (const int err : {EPERM, ENOSYS}) {
    const amdsmi_status_t status = RunWithStatCallsRefused(err, Refused::kStatxAndFstatat, [&] {
      uint32_t num_items = 0;
      EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
      EXPECT_EQ(num_items, 0U);
      uint32_t gpu_count = 0;
      EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kNoDevFds, nullptr, &gpu_count),
                AMDSMI_STATUS_SUCCESS);
      EXPECT_EQ(gpu_count, 0U);
      return AMDSMI_STATUS_SUCCESS;
    });
    if (status == AMDSMI_STATUS_NOT_SUPPORTED) {
      GTEST_SKIP() << "A seccomp filter cannot be set";
    }
    EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS) << "Both calls refused with " << strerror(err);
  }
}

// Where statx() is refused, a caller who may not read which files a process's
// fds are still gets NO_PERM for it, as where statx() is allowed.
TEST(GpuUnit, PidNamespaceLookupsReportUnreadableFdsWhereStatxIsRefused) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  // No read is reused, so each lookup below reads the process.
  ScopedLocalReadsReuseMs reuse_period(0);
  constexpr uint32_t kFdsDenied = 4325;
  ns.AddProcess(kFdsDenied, true, Node::kThisGpu, kKfdGpuId);
  ASSERT_NO_FATAL_FAILURE(ns.DenyFdLinks(kFdsDenied));
  // Root, whose CAP_DAC_OVERRIDE ignores the modes, reads as user nobody.
  auto look_up = [&] {
    const amdsmi_status_t status = RunWithStatCallsRefused(EPERM, Refused::kStatx, [&] {
      uint32_t gpu_count = 0;
      EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kFdsDenied, nullptr, &gpu_count),
                AMDSMI_STATUS_NO_PERM);
      return AMDSMI_STATUS_SUCCESS;
    });
    return status;
  };
  const amdsmi_status_t status = amd::smi::testing::RunAsUnprivilegedUser(look_up);
  if (status == AMDSMI_STATUS_NOT_SUPPORTED) {
    GTEST_SKIP() << "A seccomp filter cannot be set";
  }
  EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS);
}

// Where statx() is refused, an fd whose link readlinkat() cannot read is not
// stat'ed: ENOENT, as for an fd closed since its directory was read, leaves the
// process out as one without /dev/kfd open, and EACCES fails its read with
// NO_PERM, as where statx() is allowed. fstatat() would instead stat whatever
// file took that fd's number meanwhile, and can wait on that file's file system.
TEST(GpuUnit, PidNamespaceCallsStatNoFdWhoseLinkCannotBeReadWhereStatxIsRefused) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  // No read is reused, so each call below reads the process.
  ScopedLocalReadsReuseMs reuse_period(0);
  constexpr uint32_t kPid = 4338;
  ns.AddProcess(kPid, true, Node::kThisGpu, kKfdGpuId);
  // Found with nothing refused, so below it is found only if its fds are stat'ed.
  uint32_t num_found = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_found), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(num_found, 1U);
  struct Case {
    int err;                 // of readlinkat()
    amdsmi_status_t gpus;    // of the lookup of the process's GPUs
    amdsmi_status_t by_pid;  // of the lookup of the process
  };
  for (const Case& c : {Case{ENOENT, AMDSMI_STATUS_SUCCESS, AMDSMI_STATUS_NOT_FOUND},
                        Case{EACCES, AMDSMI_STATUS_NO_PERM, AMDSMI_STATUS_NO_PERM}}) {
    WaitOutProcessListCache();
    const amdsmi_status_t status = RunWithCallsRefused(
        [&] {
          return RefuseStatCalls(EPERM, Refused::kStatx) && RefuseCalls({__NR_readlinkat}, c.err);
        },
        [&] {
          uint32_t num_items = 0;
          EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items),
                    AMDSMI_STATUS_SUCCESS);
          EXPECT_EQ(num_items, 0U);
          uint32_t num_processes = 8;
          amdsmi_proc_info_t list[8] = {};
          EXPECT_EQ(amdsmi_get_gpu_process_list(ns.handle(), &num_processes, list),
                    AMDSMI_STATUS_SUCCESS);
          EXPECT_EQ(num_processes, 0U);
          uint32_t gpu_count = 1;
          EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kPid, nullptr, &gpu_count), c.gpus);
          if (c.gpus == AMDSMI_STATUS_SUCCESS) {
            EXPECT_EQ(gpu_count, 0U);
          }
          amdsmi_process_info_t info{};
          EXPECT_EQ(amdsmi_get_gpu_compute_process_info_by_pid(kPid, &info), c.by_pid);
          return AMDSMI_STATUS_SUCCESS;
        });
    if (status == AMDSMI_STATUS_NOT_SUPPORTED) {
      GTEST_SKIP() << "A seccomp filter cannot be set";
    }
    EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS) << "readlinkat() refused with " << strerror(c.err);
  }
}

// Where statx() is refused, a file is stat'ed only if both the fd's link and
// the link of the file that the library pins through it (O_PATH) name a path
// under /dev/, so a process that swaps the fd for another file in between gets
// nothing else stat'ed. Here a link whose text is under /dev/ while its file is
// not, as after such a swap. With fstatat() refused too, the calls find no
// process; had they tried the stat, they would fail with NOT_SUPPORTED.
TEST(GpuUnit, PidNamespaceCallsStatNoFileThatTheFdPinsOutsideDevWhereStatxIsRefused) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  ScopedLocalReadsReuseMs reuse_period(0);
  constexpr uint32_t kSwapped = 4339;
  ns.AddProcess(kSwapped, false, Node::kNone, 0);
  ns.LinkEntry(std::to_string(kSwapped) + "/fd/5", "/dev/../proc/version");
  for (const int err : {EPERM, ENOSYS}) {
    const amdsmi_status_t status = RunWithStatCallsRefused(err, Refused::kStatxAndFstatat, [&] {
      uint32_t num_items = 1;
      EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
      EXPECT_EQ(num_items, 0U);
      uint32_t gpu_count = 1;
      EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kSwapped, nullptr, &gpu_count),
                AMDSMI_STATUS_SUCCESS);
      EXPECT_EQ(gpu_count, 0U);
      amdsmi_process_info_t info{};
      EXPECT_EQ(amdsmi_get_gpu_compute_process_info_by_pid(kSwapped, &info),
                AMDSMI_STATUS_NOT_FOUND);
      return AMDSMI_STATUS_SUCCESS;
    });
    if (status == AMDSMI_STATUS_NOT_SUPPORTED) {
      GTEST_SKIP() << "A seccomp filter cannot be set";
    }
    EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS) << "Both calls refused with " << strerror(err);
  }
}

// Where statx() is refused, an fd under /dev/ whose file the library cannot pin,
// for lack of fds or memory or as the pin is refused, or cannot stat through
// this thread's fd directory, which it cannot open, fails the read, as none of
// that says anything of the file: the calls report an error rather than a
// process without /dev/kfd open.
TEST(GpuUnit, PidNamespaceCallsFailWhereAnFdsFileCannotBePinned) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  ScopedLocalReadsReuseMs reuse_period(0);
  constexpr uint32_t kPid = 4340;
  ns.AddProcess(kPid, true, Node::kThisGpu, kKfdGpuId);
  // The pin is an O_PATH open; this thread's fd directory an O_PATH open of a
  // directory.
  constexpr uint32_t kMask = O_PATH | O_DIRECTORY;
  struct Failure {
    uint32_t open;
    int err;
    amdsmi_status_t status;
  };
  for (const Failure& failure : {Failure{O_PATH, EMFILE, AMDSMI_STATUS_UNKNOWN_ERROR},
                                 Failure{O_PATH, ENFILE, AMDSMI_STATUS_UNKNOWN_ERROR},
                                 Failure{O_PATH, ENOMEM, AMDSMI_STATUS_UNKNOWN_ERROR},
                                 Failure{O_PATH, EPERM, AMDSMI_STATUS_NOT_SUPPORTED},
                                 Failure{kMask, EMFILE, AMDSMI_STATUS_UNKNOWN_ERROR},
                                 Failure{kMask, EPERM, AMDSMI_STATUS_NOT_SUPPORTED}}) {
    const amdsmi_status_t status = RunWithCallsRefused(
        [&] {
          return RefuseStatCalls(EPERM, Refused::kStatx) &&
                 RefuseOpensWith(kMask, failure.open, failure.err);
        },
        [&] {
          uint32_t num_items = 0;
          EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), failure.status);
          uint32_t num_processes = 8;
          amdsmi_proc_info_t list[8] = {};
          EXPECT_EQ(amdsmi_get_gpu_process_list(ns.handle(), &num_processes, list), failure.status);
          uint32_t gpu_count = 0;
          EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kPid, nullptr, &gpu_count), failure.status);
          amdsmi_process_info_t info{};
          EXPECT_EQ(amdsmi_get_gpu_compute_process_info_by_pid(kPid, &info), failure.status);
          return AMDSMI_STATUS_SUCCESS;
        });
    if (status == AMDSMI_STATUS_NOT_SUPPORTED) {
      GTEST_SKIP() << "A seccomp filter cannot be set";
    }
    EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS)
        << (failure.open == kMask ? "this thread's fd directory" : "the pin") << " refused with "
        << strerror(failure.err);
  }
}

// Where statx() is refused, a call from a thread with an fd table of its own
// (unshare(CLONE_FILES)) still finds the process: the pin is in that thread's
// table, which /proc/thread-self/fd shows and /proc/self/fd does not.
TEST(GpuUnit, PidNamespaceCallsFromAThreadWithItsOwnFdTableFindTheKfdProcess) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  ScopedLocalReadsReuseMs reuse_period(0);
  constexpr uint32_t kPid = 4341;
  ns.AddProcess(kPid, true, Node::kThisGpu, kKfdGpuId);
  const amdsmi_status_t status = RunWithStatCallsRefused(EPERM, Refused::kStatx, [&] {
    bool is_fd_table_own = false;
    uint32_t num_items = 0;
    amdsmi_status_t list_status = AMDSMI_STATUS_UNKNOWN_ERROR;
    std::thread own_fd_table([&] {
      is_fd_table_own = unshare(CLONE_FILES) == 0;
      if (is_fd_table_own) {
        list_status = amdsmi_get_gpu_compute_process_info(nullptr, &num_items);
      }
    });
    own_fd_table.join();
    if (!is_fd_table_own) {
      return AMDSMI_STATUS_NO_PERM;
    }
    EXPECT_EQ(list_status, AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(num_items, 1U);
    return AMDSMI_STATUS_SUCCESS;
  });
  if (status == AMDSMI_STATUS_NOT_SUPPORTED) {
    GTEST_SKIP() << "A seccomp filter cannot be set";
  }
  if (status == AMDSMI_STATUS_NO_PERM) {
    GTEST_SKIP() << "unshare(CLONE_FILES) is refused, as by Docker's default seccomp profile";
  }
  EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS);
}

// A /proc that cannot be opened as a directory fails the lists. ENOENT, as
// where the directory is gone since /proc/devices was read, fails them with
// NOT_SUPPORTED rather than give the empty list of KFD not loaded; another
// error, here EIO, with its own status, which shows that the read gets there.
TEST(GpuUnit, PidNamespaceListsFailWhereProcCannotBeOpened) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  uint32_t num_items = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(num_items, 5U);
  WaitOutProcessListCache();
  struct Failure {
    int err;
    amdsmi_status_t status;
  };
  for (const Failure& failure : {Failure{ENOENT, AMDSMI_STATUS_NOT_SUPPORTED},
                                 Failure{EIO, AMDSMI_STATUS_UNEXPECTED_SIZE}}) {
    const amdsmi_status_t status = RunWithCallsRefused(
        [&] { return RefuseDirectoryOpens(failure.err); },
        [&] {
          // Only directories fail to open.
          errno = 0;
          EXPECT_EQ(open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC), -1);
          EXPECT_EQ(errno, failure.err);
          const int null_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
          EXPECT_GE(null_fd, 0);
          close(null_fd);
          uint32_t num_found = 0;
          EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_found), failure.status)
              << strerror(failure.err);
          uint32_t num_processes = 8;
          amdsmi_proc_info_t list[8] = {};
          EXPECT_EQ(amdsmi_get_gpu_process_list(ns.handle(), &num_processes, list), failure.status)
              << strerror(failure.err);
          return AMDSMI_STATUS_SUCCESS;
        });
    if (status == AMDSMI_STATUS_NOT_SUPPORTED) {
      GTEST_SKIP() << "A seccomp filter cannot be set";
    }
    EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS) << strerror(failure.err);
  }
}

// Where /proc/devices lists no kfd, KFD is not loaded, so a lookup finds no GPU
// for a process without reading it, even one the caller may not read.
TEST(GpuUnit, PidNamespaceLookupsFindNoGpuWithoutKfdEvenForAProcessTheCallerMayNotRead) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  ScopedLocalReadsReuseMs reuse_period(0);
  constexpr uint32_t kDenied = 4326;
  ns.AddProcess(kDenied, true, Node::kThisGpu, kKfdGpuId);
  ASSERT_NO_FATAL_FAILURE(ns.DenyFdLinks(kDenied));
  ns.WriteDevices(false);
  // Root, whose CAP_DAC_OVERRIDE ignores the modes, reads as user nobody.
  auto look_up = [&] {
    uint32_t gpu_count = 1;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kDenied, nullptr, &gpu_count),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(gpu_count, 0U);
    return AMDSMI_STATUS_SUCCESS;
  };
  EXPECT_EQ(amd::smi::testing::RunAsUnprivilegedUser(look_up), AMDSMI_STATUS_SUCCESS);
}

// /proc/devices' kfd line counts where it is the file's last line without a
// newline, and only where its number is the whole of the first word.
TEST(GpuUnit, PidNamespaceLookupsReadTheKfdLineOnlyAsTheKernelWritesIt) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  ScopedLocalReadsReuseMs reuse_period(0);
  constexpr uint32_t kPid = 4327;
  ns.AddProcess(kPid, true, Node::kNone, kKfdGpuId);
  auto gpu_count = [&] {
    uint32_t count = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kPid, nullptr, &count), AMDSMI_STATUS_SUCCESS);
    return count;
  };
  // As the kernel prints them ("%3d %s").
  auto line = [](uint32_t major, const char* suffix) {
    char text[64];
    snprintf(text, sizeof(text), "%3u%s", major, suffix);
    return std::string(text);
  };
  const std::string head = "Character devices:\n" + line(files->render_node.major, " drm\n");
  ns.WriteDevicesText(head + line(files->kfd.major, " kfd"));
  EXPECT_EQ(gpu_count(), 1U) << "kfd as the last line, without a newline";
  ns.WriteDevicesText(head + line(files->kfd.major, "x kfd\n"));
  EXPECT_EQ(gpu_count(), 0U) << "a letter after kfd's major";
  ns.WriteDevices(true);
  EXPECT_EQ(gpu_count(), 1U) << "the file as the mock writes it";
}

// A read kept for a process drops the reads too old to reuse, and keeps those
// young enough. Reuse is then made a minute long: a dropped read is read again,
// a kept one is reused. The period is changed between the reads so that the
// test need not wait it out. Where a stall puts a second between the young read
// and the one that drops the old one, the young one may be dropped too, so the
// check that it is reused is skipped.
TEST(GpuUnit, PidNamespaceProcessGpusDropOnlyTheReadsTooOldToReuse) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  // Restores the default period at the end; set below as the test goes.
  ScopedLocalReadsReuseMs reuse_period(0);
  constexpr uint32_t kFirst = 4328;
  constexpr uint32_t kOld = 4329;
  constexpr uint32_t kYoung = 4330;
  constexpr uint32_t kLast = 4331;
  for (const uint32_t pid : {kFirst, kOld, kYoung, kLast}) {
    ns.AddProcess(pid, true, Node::kNone, kKfdGpuId);
    ns.WriteStartTime(pid, 1000);
  }
  auto gpus_of = [](uint32_t pid) {
    std::vector<uint32_t> indices(4);
    auto count = static_cast<uint32_t>(indices.size());
    EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(pid, indices.data(), &count),
              AMDSMI_STATUS_SUCCESS)
        << "pid " << pid;
    indices.resize(std::min<size_t>(count, indices.size()));
    return indices;
  };
  const std::vector<uint32_t> this_gpu = {ns.index()};
  // Kept with no reuse, this read drops every earlier one, so the drop below is
  // the first in a period.
  EXPECT_EQ(gpus_of(kFirst), this_gpu);
  amd::smi::SetLocalReadsReuseMsForTesting(kAMinuteMs);
  EXPECT_EQ(gpus_of(kOld), this_gpu);
  constexpr int64_t kASecondMs = 1000;
  std::this_thread::sleep_for(std::chrono::milliseconds(kASecondMs + 100));
  const auto young_read_start = std::chrono::steady_clock::now();
  EXPECT_EQ(gpus_of(kYoung), this_gpu);
  // Kept with a period of a second, this read drops kOld's, over a second old,
  // and keeps kYoung's, made just before.
  amd::smi::SetLocalReadsReuseMsForTesting(kASecondMs);
  EXPECT_EQ(gpus_of(kLast), this_gpu);
  const auto young_to_last = std::chrono::steady_clock::now() - young_read_start;
  amd::smi::SetLocalReadsReuseMsForTesting(kAMinuteMs);
  ns.MoveQueue(kOld, kOtherKfdGpuId);
  ns.MoveQueue(kYoung, kOtherKfdGpuId);
  EXPECT_EQ(gpus_of(kOld), std::vector<uint32_t>{ns.other_index()}) << "read again";
  if (young_to_last >= std::chrono::milliseconds(kASecondMs)) {
    GTEST_SKIP() << "kYoung's and kLast's reads took "
                 << std::chrono::duration_cast<std::chrono::milliseconds>(young_to_last).count()
                 << " ms, so kYoung's may have been dropped";
  }
  EXPECT_EQ(gpus_of(kYoung), this_gpu) << "reused";
}

// A lookup of the render nodes a process holds open reuses the read that a
// lookup of its GPUs kept, under the same checks, rather than read its fds
// again: within the period it reports a render node closed since that read.
TEST(GpuUnit, PidNamespaceHeldRenderNodesReuseTheReadOfTheProcessGpus) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  ScopedLocalReadsReuseMs reuse_period(kAMinuteMs);
  // A queue on this GPU, and the other GPU's render node held open.
  constexpr uint32_t kPid = 4332;
  ns.AddProcess(kPid, true, Node::kOtherGpu, kKfdGpuId);
  ns.WriteStartTime(kPid, 1000);
  uint32_t gpu_count = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_gpus(kPid, nullptr, &gpu_count), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(gpu_count, 1U);
  ns.CloseRenderNode(kPid);
  const std::unordered_set<uint64_t> other_gpu = {kOtherKfdGpuId};
  std::unordered_set<uint64_t> held;
  EXPECT_EQ(amd::smi::GetKfdGpuIdsForPid(kPid, &held), 0);
  EXPECT_EQ(held, other_gpu) << "reused";
  // The PID now names another process: read again.
  ns.WriteStartTime(kPid, 2000);
  EXPECT_EQ(amd::smi::GetKfdGpuIdsForPid(kPid, &held), 0);
  EXPECT_TRUE(held.empty()) << "read again for another start time";
  ns.WriteStartTime(kPid, 1000);
  // With no reuse, the lookup reads the fds again.
  amd::smi::SetLocalReadsReuseMsForTesting(0);
  EXPECT_EQ(amd::smi::GetKfdGpuIdsForPid(kPid, &held), 0);
  EXPECT_TRUE(held.empty()) << "read again with no reuse";
  // A caller who may not read the process reads it again, and fails.
  amd::smi::SetLocalReadsReuseMsForTesting(kAMinuteMs);
  ASSERT_NO_FATAL_FAILURE(ns.DenyFdLinks(kPid));
  auto look_up = [&] {
    std::unordered_set<uint64_t> unprivileged_held;
    EXPECT_EQ(amd::smi::GetKfdGpuIdsForPid(kPid, &unprivileged_held), EACCES);
    return AMDSMI_STATUS_SUCCESS;
  };
  EXPECT_EQ(amd::smi::testing::RunAsUnprivilegedUser(look_up), AMDSMI_STATUS_SUCCESS);
}

// Within the period, a process that closed /dev/kfd since its GPUs were read
// still has them; with no reuse it has none.
TEST(GpuUnit, PidNamespaceProcessGpusAreReusedAfterDevKfdIsClosedWithinThePeriod) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  ScopedLocalReadsReuseMs reuse_period(kAMinuteMs);
  constexpr uint32_t kPid = 4333;
  ns.AddProcess(kPid, true, Node::kNone, kKfdGpuId);
  ns.WriteStartTime(kPid, 1000);
  uint32_t gpu_count = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_gpus(kPid, nullptr, &gpu_count), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(gpu_count, 1U);
  ns.CloseKfd(kPid);
  EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kPid, nullptr, &gpu_count), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(gpu_count, 1U) << "reused";
  amd::smi::SetLocalReadsReuseMsForTesting(0);
  EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kPid, nullptr, &gpu_count), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(gpu_count, 0U) << "read again";
}

// A mock /proc whose self/ns/pid links to `target`, or is missing when it is
// empty, as the library reads the PID namespace.
class MockPidNamespaceLink {
 public:
  explicit MockPidNamespaceLink(const std::string& target) {
    std::filesystem::create_directories(proc_.root() + "/self/ns");
    Relink(target);
    amd::smi::SetProcPathRootForTesting(proc_.root().c_str());
  }
  ~MockPidNamespaceLink() { amd::smi::SetProcPathRootForTesting(nullptr); }

  MockPidNamespaceLink(const MockPidNamespaceLink&) = delete;
  MockPidNamespaceLink& operator=(const MockPidNamespaceLink&) = delete;

  void Relink(const std::string& target) {
    const std::string link = proc_.root() + "/self/ns/pid";
    std::filesystem::remove(link);
    if (!target.empty()) {
      std::filesystem::create_symlink(target, link);
    }
  }

 private:
  FakeSysfsTree proc_;
};

// /proc/self/ns/pid of the initial PID namespace, made from the kernel's
// PROC_PID_INIT_INO (include/linux/proc_ns.h) as the kernel prints it, so that a
// wrong copy of it in the library fails.
std::string InitialPidNamespace() { return "pid:[" + std::to_string(0xEFFFFFFCU) + "]"; }

// Another PID namespace's /proc/self/ns/pid.
constexpr char kOtherPidNamespace[] = "pid:[4026532001]";

TEST(GpuUnit, PidNamespaceCallsReportAFailedReadOfADirectoryInProc) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  uint32_t num_items = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(num_items, 5U);
  WaitOutProcessListCache();

  // Reading directory entries fails. The lists, which read those of /proc, and
  // the lookups, which read those of a process's fd directory, report that
  // rather than leave out what they did not read: NOT_SUPPORTED where a seccomp
  // profile refuses the read (EPERM or ENOSYS), and the read's own error else.
  auto read_lists = [&](int err, amdsmi_status_t expected) {
    const amd::smi::UniqueDir dev(opendir("/dev"));
    EXPECT_NE(dev, nullptr);
    if (dev) {
      errno = 0;
      const dirent* entry = readdir(dev.get());
      const int readdir_errno = errno;
      EXPECT_EQ(entry, nullptr);
      EXPECT_EQ(readdir_errno, err);
    }
    uint32_t listed = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &listed), expected);
    uint32_t num_processes = 8;
    amdsmi_proc_info_t list[8] = {};
    EXPECT_EQ(amdsmi_get_gpu_process_list(ns.handle(), &num_processes, list), expected);
    uint32_t gpu_count = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count), expected);
    amdsmi_process_info_t info{};
    EXPECT_EQ(amdsmi_get_gpu_compute_process_info_by_pid(kQueueAndNode, &info), expected);
    return AMDSMI_STATUS_SUCCESS;
  };
  // EIO gives UNEXPECTED_SIZE, as ErrnoToRsmiStatus() maps it.
  bool is_first = true;
  for (const auto& [err, expected] : {std::pair{EPERM, AMDSMI_STATUS_NOT_SUPPORTED},
                                      std::pair{ENOSYS, AMDSMI_STATUS_NOT_SUPPORTED},
                                      std::pair{EIO, AMDSMI_STATUS_UNEXPECTED_SIZE}}) {
    const amdsmi_status_t status = RunWithCallsRefused(
        [err = err] { return RefuseDirectoryReads(err); },
        [&read_lists, err = err, expected = expected] { return read_lists(err, expected); });
    // Where the first filter cannot be set, before any call is checked, none
    // can; a later one that cannot fails the test.
    if (is_first && status == AMDSMI_STATUS_NOT_SUPPORTED) {
      GTEST_SKIP() << "A seccomp filter cannot be set";
    }
    is_first = false;
    EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS) << "Directory reads refused with " << strerror(err);
  }
}

TEST(GpuUnit, PidNamespaceCallsFailWhereReadingProcDevicesGivesEnoent) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  uint32_t num_items = 0;
  ASSERT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &num_items), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(num_items, 5U);
  WaitOutProcessListCache();

  // The read of /proc/devices fails with ENOENT, which procfs does not give.
  // The lists and a lookup report NOT_SUPPORTED, as for no /proc/devices,
  // rather than find no process or no GPU, as if KFD were not loaded. Every
  // read() of the child fails: a lookup's read of the process's stat then only
  // leaves its start time unknown, so the error is that of /proc/devices. With
  // no reuse, the lookup reads /proc/devices itself, whatever the listings left.
  ScopedLocalReadsReuseMs reuse_period(0);
  auto read_processes = [&] {
    uint32_t listed = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &listed), AMDSMI_STATUS_NOT_SUPPORTED);
    uint32_t num_processes = 8;
    amdsmi_proc_info_t list[8] = {};
    EXPECT_EQ(amdsmi_get_gpu_process_list(ns.handle(), &num_processes, list),
              AMDSMI_STATUS_NOT_SUPPORTED);
    uint32_t gpu_count = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
              AMDSMI_STATUS_NOT_SUPPORTED);
    return AMDSMI_STATUS_SUCCESS;
  };
  const amdsmi_status_t status =
      RunWithCallsRefused([] { return RefuseReads(ENOENT); }, read_processes);
  if (status == AMDSMI_STATUS_NOT_SUPPORTED) {
    GTEST_SKIP() << "A seccomp filter cannot be set";
  }
  EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS);
}

// The number of fds this process has open, the one that lists them included.
size_t OpenFdCount() {
  return static_cast<size_t>(std::distance(std::filesystem::directory_iterator("/proc/self/fd"),
                                           std::filesystem::directory_iterator{}));
}

TEST(GpuUnit, PidNamespaceCallsCloseTheFilesTheyOpen) {
  const auto files = FindGpuFiles();
  if (!files) {
    GTEST_SKIP() << "No character devices to stand for /dev/kfd and render nodes";
  }
  ScopedAmdsmiInit smi_init;
  MockPidNamespace ns(*files);
  AddProcesses(&ns);
  // A listing finds the six processes that hold /dev/kfd: five of
  // AddProcesses()'s and kBrokenMaps. Lookups read kQueueAndNode's GPUs once and
  // then reuse them, for a minute here, read kNodeOnly's, which has no start
  // time, each time, and fail to read kBrokenMaps's maps.
  ScopedLocalReadsReuseMs reuse_period(kAMinuteMs);
  ns.WriteStartTime(kQueueAndNode, 1000);
  constexpr uint32_t kBrokenMaps = 4321;
  ns.AddProcess(kBrokenMaps, true, Node::kNone, kKfdGpuId);
  ns.BreakMaps(kBrokenMaps);
  auto call = [] {
    uint32_t listed = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_info(nullptr, &listed), AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(listed, 6U);
    uint32_t gpu_count = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kQueueAndNode, nullptr, &gpu_count),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(gpu_count, 1U);
    gpu_count = 0;
    EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kNodeOnly, nullptr, &gpu_count),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(gpu_count, 1U);
    EXPECT_EQ(amdsmi_get_gpu_compute_process_gpus(kBrokenMaps, nullptr, &gpu_count),
              AMDSMI_STATUS_FILE_ERROR);
  };
  // The first calls may open files that stay open, such as a log, and the
  // second is the first to reuse kQueueAndNode's read.
  call();
  call();
  const size_t fds = OpenFdCount();
  constexpr int kRounds = 20;
  for (int i = 0; i < kRounds; ++i) {
    call();
  }
  EXPECT_EQ(OpenFdCount(), fds);
}

TEST(GpuUnit, PidNamespaceOfTheInitialInodeIsTheHosts) {
  MockPidNamespaceLink link(InitialPidNamespace());
  EXPECT_FALSE(amd::smi::IsKfdPidNamespaced());
}

TEST(GpuUnit, PidNamespaceOfAnotherInodeIsAnotherOne) {
  // Another inode, and a name that starts with the initial namespace's.
  for (const std::string& target : {std::string(kOtherPidNamespace), InitialPidNamespace() + "0"}) {
    MockPidNamespaceLink link(target);
    EXPECT_TRUE(amd::smi::IsKfdPidNamespaced()) << target;
  }
}

TEST(GpuUnit, PidNamespaceThatCannotBeReadIsAnotherOne) {
  MockPidNamespaceLink link("");
  EXPECT_TRUE(amd::smi::IsKfdPidNamespaced());
}

TEST(GpuUnit, PidNamespaceOfThisProcessIsReadFromProc) {
  // Without a test /proc, the answer is this process's /proc/self/ns/pid, in
  // whichever namespace the tests run. Only in the host's namespace does reading
  // the wrong path change the answer: elsewhere both are "another namespace".
  const std::string link = std::filesystem::read_symlink("/proc/self/ns/pid").string();
  EXPECT_EQ(amd::smi::IsKfdPidNamespaced(), link != InitialPidNamespace()) << link;
}

TEST(GpuUnit, PidNamespaceIsReadAgainInAForkedChild) {
  MockPidNamespaceLink link(InitialPidNamespace());
  ASSERT_FALSE(amd::smi::IsKfdPidNamespaced());
  // As after unshare(CLONE_NEWPID): this process keeps the namespace it read, and
  // a child it forks is in the new one.
  link.Relink(kOtherPidNamespace);
  EXPECT_FALSE(amd::smi::IsKfdPidNamespaced());
  const pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    _exit(amd::smi::IsKfdPidNamespaced() ? 0 : 1);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << "status " << status;
}

}  // namespace
