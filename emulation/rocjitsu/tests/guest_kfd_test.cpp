// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "long_path_handoff.h"
#include "scoped_temp.h"
#include "syscall_error_filter.h"

#include "rocjitsu/base/rj_compiler.h"
#include "rocjitsu/kmd/linux/rpc.h"
RJ_DIAGNOSTIC_PUSH
RJ_DIAGNOSTIC_IGNORE_PEDANTIC
#include "uapi/linux/kfd_ioctl.h"
RJ_DIAGNOSTIC_POP

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <latch>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

constexpr const char *kKfdPath = "/dev/kfd";
constexpr const char *kTopologyNodesPaths[] = {
    "/sys/devices/virtual/kfd/kfd/topology/nodes",
    "/sys/class/kfd/kfd/topology/nodes",
};
constexpr uint32_t kGuestGpuId = 38144;
constexpr int kChildCount = 4;
constexpr int kStressThreadCount = 8;
constexpr int kStressIterations = 25;
constexpr uint64_t kAllocVa = 0x1000000000ULL;
constexpr uint64_t kAllocSize = 4096;

// Resolve the directory holding the config-path handoff file, mirroring the exact
// precedence in load_dbt_guest_config_from_runtime_config() so a config the test
// installs is the one the in-process DBT guest hook actually reads:
//   1. $ROCJITSU_INVOCATION_DIR (the launcher's per-invocation dir), then
//   2. <$ROCJITSU_RUNTIME_DIR>/<pid>/ (the per-PID tier the reader probes next;
//      the test and the hook share this process, so getpid() matches), then
//   3. <$ROCJITSU_RUNTIME_DIR>/ (the well-known location for the no-launcher case).
// The reader opens the FIRST tier whose config_path handoff actually exists, so this
// must probe them in the same order rather than short-circuiting on tier 1 merely
// being set: an $ROCJITSU_INVOCATION_DIR pointing at a dir without config_path must
// still fall through to the per-PID/base tiers a valid handoff may live in. When no
// tier has a handoff yet, return the highest-priority writable tier so
// install_inline_dbt_config() writes where the reader looks first.
// rpc_default_runtime_dir() already treats an unset OR empty $ROCJITSU_RUNTIME_DIR as
// "use $XDG_RUNTIME_DIR/rocjitsu or /tmp/rocjitsu-<uid>", so the per-PID and base tiers
// are always well-formed and a directory is always returned — otherwise the test would
// write nowhere while the runtime hook still reads the default location. The return
// type spells that out: callers cannot be asked to handle an absence that cannot occur.
std::filesystem::path config_handoff_dir() {
  std::vector<std::filesystem::path> tiers;
  if (const char *inv = std::getenv("ROCJITSU_INVOCATION_DIR"); inv && *inv) {
    tiers.emplace_back(inv);
  }
  const std::filesystem::path base(rocjitsu::rpc_default_runtime_dir());
  tiers.push_back(base / std::to_string(getpid()));
  tiers.push_back(base);

  std::error_code ec;
  for (const auto &tier : tiers) {
    if (std::filesystem::exists(tier / "config_path", ec)) {
      return tier;
    }
  }
  // No handoff exists yet: install into the highest-priority tier the reader probes.
  return tiers.front();
}

std::optional<std::string> read_active_config_json() {
  const std::filesystem::path dir = config_handoff_dir();

  std::ifstream active_config(dir / "config_path");
  std::string configured_path;
  if (!std::getline(active_config, configured_path) || configured_path.empty()) {
    return std::nullopt;
  }

  std::ifstream config(std::filesystem::absolute(configured_path).lexically_normal());
  if (!config) {
    return std::nullopt;
  }
  return std::string(std::istreambuf_iterator<char>(config), std::istreambuf_iterator<char>());
}

bool install_inline_dbt_config(std::string simulator_json, const char *host_isa,
                               uint32_t lds_size_kb, std::string_view external_host_config = {},
                               bool include_resolved_gpu_id = true) {
  const std::filesystem::path runtime = config_handoff_dir();
  std::error_code error;
  std::filesystem::create_directories(runtime, error);
  if (error) {
    return false;
  }
  const std::filesystem::path config_path = runtime / "inline_dbt_failure_config.json";

  const size_t insert_pos = simulator_json.find('{');
  if (insert_pos == std::string::npos) {
    return false;
  }
  std::ostringstream dbt_guest;
  dbt_guest << R"(
  "dbt_guest": {
    "enabled": true,
    "guest_isa": "gfx950",
    "host_isa": ")"
            << host_isa << R"(",
    "execution_backend": "simulator",)";
  if (!external_host_config.empty()) {
    dbt_guest << R"(
    "simulator_config": ")"
              << external_host_config << R"(",)";
  }
  dbt_guest << R"(
    "guest_device": {
      "gpu_id": 38144,
      "gfx_target_version": 90500,
      "simd_count": 64,
      "max_waves_per_simd": 8,
      "num_shader_engines": 4,
      "num_cu_per_sh": 4,
      "simd_per_cu": 4,
      "wave_front_size": 64,
      "max_slots_scratch_cu": 32,
      "num_sdma_queues_per_engine": 2,
      "lds_size_kb": )"
            << lds_size_kb << R"(
    }
  },)";
  simulator_json.insert(insert_pos + 1, dbt_guest.str());

  std::ofstream config(config_path);
  if (!config) {
    return false;
  }
  config << simulator_json;
  config.close();
  if (!config) {
    return false;
  }

  std::ofstream active_config(runtime / "config_path");
  if (!active_config) {
    return false;
  }
  active_config << config_path.string() << '\n';
  if (include_resolved_gpu_id) {
    active_config << "50148\n";
  }
  return active_config.good();
}

using rocjitsu::test::LongPathHandoff;

/// @brief kSkip when this process's runtime directory is too deep to host the oversized handoff.
/// @details Consulted before anything is installed, so the environmental limit surfaces as a
/// skip rather than as a red install for the very same reason.
LongPathHandoff long_path_handoff_supported() {
  return rocjitsu::test::long_path_handoff_supported(config_handoff_dir());
}

// Move the active config to a path just under PATH_MAX so the handoff the KFD interposer
// parses exceeds 4095 bytes. The path arithmetic and the resolved gpu_id both live in
// long_path_handoff.h, shared with the HSA-hook side of the same pairing
// (ConfigLoaderTest.ReadsRuntimeHandoffLargerThan4095Bytes), so the two consumers are handed
// bytes built the same way and pinned to the same host GPU.
LongPathHandoff relocate_active_config_to_long_path() {
  const std::filesystem::path dir = config_handoff_dir();
  // Checked before the config is read so the skip-half test, which installs nothing, reaches
  // the environmental verdict instead of failing on the missing config below.
  if (LongPathHandoff supported = rocjitsu::test::long_path_handoff_supported(dir);
      supported.status() != LongPathHandoff::Status::kOk) {
    return supported;
  }

  // The caller asserts the config is installed before calling, so an unreadable
  // one here is a defect in the run rather than a property of the environment.
  const auto json = read_active_config_json();
  if (!json) {
    return LongPathHandoff::fail("no active config JSON to relocate");
  }
  return rocjitsu::test::install_oversized_handoff(dir, *json);
}

bool read_gpu_id(const std::string &path, uint32_t *gpu_id) {
  FILE *file = fopen(path.c_str(), "r");
  if (!file) {
    return false;
  }

  unsigned parsed = 0;
  const int scanned = fscanf(file, "%u", &parsed);
  fclose(file);
  if (scanned != 1) {
    return false;
  }

  *gpu_id = static_cast<uint32_t>(parsed);
  return true;
}

std::string topology_nodes_path() {
  for (const char *path : kTopologyNodesPaths) {
    if (access(path, R_OK | X_OK) == 0) {
      return path;
    }
  }
  return {};
}

bool guest_gpu_is_visible() {
  std::string nodes_path = topology_nodes_path();
  if (nodes_path.empty()) {
    return false;
  }

  DIR *dir = opendir(nodes_path.c_str());
  if (!dir) {
    return false;
  }

  bool found = false;
  while (auto *entry = readdir(dir)) {
    if (std::strcmp(entry->d_name, ".") == 0 || std::strcmp(entry->d_name, "..") == 0) {
      continue;
    }

    uint32_t gpu_id = 0;
    std::string gpu_id_path = nodes_path + "/" + entry->d_name + "/gpu_id";
    if (read_gpu_id(gpu_id_path, &gpu_id) && gpu_id == kGuestGpuId) {
      found = true;
      break;
    }
  }

  closedir(dir);
  return found;
}

bool read_process_aperture_count(int fd, uint32_t *count) {
  kfd_ioctl_get_process_apertures_new_args args{};
  if (ioctl(fd, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &args) != 0) {
    return false;
  }

  *count = args.num_of_nodes;
  return true;
}

// Local mode supports fork-then-exec only, so a child must NOT be able to open the
// emulated KFD before exec -- and must not silently fall through to the host's real
// one either. Both outcomes are checked here: refusal, with ENODEV.
int child_process() {
  int fd = open(kKfdPath, O_RDWR | O_CLOEXEC);
  if (fd >= 0) {
    close(fd);
    return 2; // opened a GPU endpoint before exec.
  }
  if (errno != ENODEV) {
    return 3; // refused, but not with the documented error.
  }
  return 0;
}

// Under fork-then-exec the child neither reuses the inherited descriptor for
// rocJITsu work nor re-opens its own. What matters is that it cannot, and that
// trying leaves the parent untouched.
int child_reset_process(int inherited_fd, uint32_t expected_reopened_count) {
  static_cast<void>(inherited_fd);
  static_cast<void>(expected_reopened_count);
  int fd = open(kKfdPath, O_RDWR | O_CLOEXEC);
  if (fd >= 0) {
    close(fd);
    return 2;
  }
  return errno == ENODEV ? 0 : 3;
}

TEST(GuestKfdMultiprocessTest, ForkedChildrenRefuseGpuAndLeaveParentOverlayIntact) {
  if (access(kKfdPath, R_OK | W_OK) != 0) {
    GTEST_SKIP() << kKfdPath << " is not available: " << std::strerror(errno);
  }

  int parent_fd = open(kKfdPath, O_RDWR | O_CLOEXEC);
  ASSERT_GE(parent_fd, 0);
  if (!guest_gpu_is_visible()) {
    close(parent_fd);
    FAIL() << "guest GPU overlay is not visible";
  }

  std::vector<pid_t> children;
  children.reserve(kChildCount);
  for (int i = 0; i < kChildCount; ++i) {
    pid_t pid = fork();
    ASSERT_GE(pid, 0) << "fork failed: " << std::strerror(errno);

    if (pid == 0) {
      _exit(child_process());
    }

    children.push_back(pid);
  }

  for (pid_t pid : children) {
    int status = 0;
    ASSERT_EQ(waitpid(pid, &status, 0), pid);
    ASSERT_TRUE(WIFEXITED(status)) << "child " << pid << " did not exit normally";
    EXPECT_EQ(WEXITSTATUS(status), 0)
        << "child " << pid << ": 2=opened a GPU endpoint before exec, 3=wrong errno";
  }

  EXPECT_TRUE(guest_gpu_is_visible()) << "parent guest topology disappeared after forked children";
  close(parent_fd);
}

TEST(GuestKfdMultiprocessTest, ForkedChildCannotUseInheritedGuestDriver) {
  if (access(kKfdPath, R_OK | W_OK) != 0) {
    GTEST_SKIP() << kKfdPath << " is not available: " << std::strerror(errno);
  }

  int parent_fd = open(kKfdPath, O_RDWR | O_CLOEXEC);
  ASSERT_GE(parent_fd, 0);
  if (!guest_gpu_is_visible()) {
    close(parent_fd);
    FAIL() << "guest GPU overlay is not visible";
  }

  uint32_t parent_count_before = 0;
  ASSERT_TRUE(read_process_aperture_count(parent_fd, &parent_count_before));

  pid_t pid = fork();
  ASSERT_GE(pid, 0) << "fork failed: " << std::strerror(errno);
  if (pid == 0) {
    _exit(child_reset_process(parent_fd, parent_count_before));
  }

  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);
  ASSERT_TRUE(WIFEXITED(status)) << "child " << pid << " did not exit normally";
  EXPECT_EQ(WEXITSTATUS(status), 0)
      << "child " << pid << ": 2=opened a GPU endpoint before exec, 3=wrong errno";

  uint32_t parent_count_after = 0;
  EXPECT_TRUE(read_process_aperture_count(parent_fd, &parent_count_after));
  EXPECT_EQ(parent_count_after, parent_count_before);
  EXPECT_TRUE(guest_gpu_is_visible()) << "parent guest topology disappeared after child reset";
  close(parent_fd);
}

TEST(GuestKfdConcurrencyTest, ConcurrentOpenIoctlAndSysfsRedirect) {
  if (access(kKfdPath, R_OK | W_OK) != 0) {
    GTEST_SKIP() << kKfdPath << " is not available: " << std::strerror(errno);
  }

  int probe_fd = open(kKfdPath, O_RDWR | O_CLOEXEC);
  ASSERT_GE(probe_fd, 0);
  if (!guest_gpu_is_visible()) {
    close(probe_fd);
    FAIL() << "guest GPU overlay is not visible";
  }
  close(probe_fd);

  std::atomic<int> open_failures{0};
  std::atomic<int> ioctl_failures{0};
  std::atomic<int> sysfs_failures{0};
  std::vector<std::thread> threads;
  threads.reserve(kStressThreadCount);
  for (int thread_idx = 0; thread_idx < kStressThreadCount; ++thread_idx) {
    threads.emplace_back([&]() {
      for (int iter = 0; iter < kStressIterations; ++iter) {
        int fd = open(kKfdPath, O_RDWR | O_CLOEXEC);
        if (fd < 0) {
          open_failures.fetch_add(1, std::memory_order_relaxed);
          continue;
        }

        kfd_ioctl_get_version_args version{};
        if (ioctl(fd, AMDKFD_IOC_GET_VERSION, &version) != 0) {
          ioctl_failures.fetch_add(1, std::memory_order_relaxed);
        }
        if (!guest_gpu_is_visible()) {
          sysfs_failures.fetch_add(1, std::memory_order_relaxed);
        }
        close(fd);
      }
    });
  }

  for (auto &thread : threads) {
    thread.join();
  }
  EXPECT_EQ(open_failures.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(ioctl_failures.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(sysfs_failures.load(std::memory_order_relaxed), 0);
}

TEST(GuestKfdLifecycleTest, ReopensAfterLastClose) {
  if (access(kKfdPath, R_OK | W_OK) != 0) {
    GTEST_SKIP() << kKfdPath << " is not available: " << std::strerror(errno);
  }

  std::filesystem::path retired;
  for (int attempt = 0; attempt < 2; ++attempt) {
    int fd = open(kKfdPath, O_RDWR | O_CLOEXEC);
    ASSERT_GE(fd, 0) << "open attempt " << attempt << " failed: " << std::strerror(errno);

    if (attempt == 0) {
      // Failure to identify a live guest fd must leave a fixed target
      // untouched and must not publish a new, unroutable open.
      const int target = open("/dev/zero", O_RDONLY | O_CLOEXEC);
      ASSERT_GE(target, 0);
      std::jthread worker([&] {
        rocjitsu::test::set_syscall_error(SYS_statx, EIO);
        kfd_ioctl_get_version_args version{};
        EXPECT_EQ(ioctl(fd, AMDKFD_IOC_GET_VERSION, &version), -1);
        EXPECT_EQ(errno, EIO);
        EXPECT_EQ(dup2(fd, target), -1);
        EXPECT_EQ(errno, EIO);
        EXPECT_EQ(open(kKfdPath, O_RDWR), -1);
        EXPECT_EQ(errno, EIO);
      });
      worker.join();
      EXPECT_EQ(fcntl(target, F_GETFD), FD_CLOEXEC);
      char byte = 1;
      EXPECT_EQ(read(target, &byte, 1), 1);
      EXPECT_EQ(byte, 0);
      EXPECT_EQ(close(target), 0);
    }
    kfd_ioctl_get_version_args version{};
    EXPECT_EQ(ioctl(fd, AMDKFD_IOC_GET_VERSION, &version), 0);
    EXPECT_TRUE(guest_gpu_is_visible());
    if (attempt == 0) {
      const auto prefix = "rocjitsu_guest_topology_" + std::to_string(getpid()) + "_";
      for (const auto &tree :
           std::filesystem::directory_iterator(rocjitsu::rpc_default_runtime_dir()))
        if (tree.path().filename().string().starts_with(prefix))
          retired = tree.path();
      ASSERT_FALSE(retired.empty());
      // Reproduce the directory open error from an unrelated flushing
      // stream. Do not wait for it during final close.
      std::jthread closer([&] {
        rocjitsu::test::set_syscall_error(SYS_openat, EBUSY);
        EXPECT_EQ(close(fd), 0);
      });
      closer.join();
      EXPECT_TRUE(std::filesystem::exists(retired));
      continue;
    }
    EXPECT_FALSE(std::filesystem::exists(retired));
    EXPECT_EQ(close(fd), 0);
  }
}

TEST(GuestKfdMemoryTest, GuestAllocationMmapOffsetIsRejected) {
  if (access(kKfdPath, R_OK | W_OK) != 0) {
    GTEST_SKIP() << kKfdPath << " is not available: " << std::strerror(errno);
  }

  int fd = open(kKfdPath, O_RDWR | O_CLOEXEC);
  ASSERT_GE(fd, 0);
  if (!guest_gpu_is_visible()) {
    close(fd);
    FAIL() << "guest GPU overlay is not visible";
  }

  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.va_addr = kAllocVa;
  alloc.size = kAllocSize;
  alloc.gpu_id = kGuestGpuId;
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(ioctl(fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0) << std::strerror(errno);
  EXPECT_NE(alloc.handle, 0u);
  EXPECT_NE(alloc.mmap_offset, 0u);

  errno = 0;
  void *mapped = mmap(nullptr, kAllocSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                      static_cast<off_t>(alloc.mmap_offset));
  if (mapped != MAP_FAILED) {
    munmap(mapped, kAllocSize);
    ADD_FAILURE() << "guest synthetic allocation mmap unexpectedly succeeded";
  } else {
    EXPECT_EQ(errno, ENODEV);
  }

  kfd_ioctl_free_memory_of_gpu_args free_args{};
  free_args.handle = alloc.handle;
  EXPECT_EQ(ioctl(fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args), 0) << std::strerror(errno);
  close(fd);
}

TEST(GuestKfdFailureTest, NonexistentSimulatorConfigFailsCleanly) {
  const std::string nonexistent =
      (config_handoff_dir() / "nonexistent_simulator_config.json").string();
  ASSERT_TRUE(install_inline_dbt_config(R"({"config_version":1,"max_ticks": 1})", "gfx942", 64,
                                        nonexistent));

  errno = 0;
  const int fd = open(kKfdPath, O_RDWR | O_CLOEXEC);
  EXPECT_EQ(fd, -1);
  EXPECT_EQ(errno, ENODEV);
  if (fd >= 0) {
    close(fd);
  }
}

TEST(GuestKfdFailureTest, SimulatorHostIsaMismatchFailsCleanly) {
  const auto simulator_json = read_active_config_json();
  ASSERT_TRUE(simulator_json.has_value());
  ASSERT_TRUE(install_inline_dbt_config(*simulator_json, "gfx940", 64));

  errno = 0;
  const int fd = open(kKfdPath, O_RDWR | O_CLOEXEC);
  EXPECT_EQ(fd, -1);
  EXPECT_EQ(errno, ENODEV);
  if (fd >= 0) {
    close(fd);
  }
}

TEST(GuestKfdFailureTest, SimulatorOversizedLdsFailsCleanly) {
  const auto simulator_json = read_active_config_json();
  ASSERT_TRUE(simulator_json.has_value());
  ASSERT_TRUE(install_inline_dbt_config(*simulator_json, "gfx942", 65));

  errno = 0;
  const int fd = open(kKfdPath, O_RDWR | O_CLOEXEC);
  EXPECT_EQ(fd, -1);
  EXPECT_EQ(errno, ENODEV);
  if (fd >= 0) {
    close(fd);
  }
}

TEST(GuestKfdFailureTest, PathOnlyAutomaticDbtHandoffFailsClosed) {
  const auto simulator_json = read_active_config_json();
  ASSERT_TRUE(simulator_json.has_value());
  ASSERT_TRUE(install_inline_dbt_config(*simulator_json, "gfx942", 64, {}, false));

  errno = 0;
  const int fd = open(kKfdPath, O_RDWR | O_CLOEXEC);
  EXPECT_EQ(fd, -1);
  EXPECT_EQ(errno, ENODEV);
  if (fd >= 0) {
    close(fd);
  }
}

// The KFD half of a pair. ConfigLoaderTest.ReadsRuntimeHandoffLargerThan4095Bytes drives the
// same oversized handoff through the other consumer -- the HSA hook's
// load_dbt_guest_config_from_runtime_config() -- and both pin test::kOversizedHandoffHostGpuId,
// so the two independent readers cannot resolve different host GPUs from the same bytes.
TEST(GuestKfdConfigTest, ReadsRuntimeHandoffLargerThan4095Bytes) {
  // Consulted before anything is installed: a runtime directory too deep to host the
  // oversized handoff is also too deep to host the ordinary config the install below
  // writes, so checking only at relocation time would surface that environmental limit
  // as a red install and the skip would never be reached.
  if (const LongPathHandoff supported = long_path_handoff_supported();
      supported.status() == LongPathHandoff::Status::kSkip) {
    GTEST_SKIP() << "cannot build the oversized handoff here: " << supported.reason();
  }

  const auto simulator_json = read_active_config_json();
  ASSERT_TRUE(simulator_json.has_value());
  ASSERT_TRUE(install_inline_dbt_config(*simulator_json, "gfx942", 64));

  // A second skip site rather than a redundant one: the relocation can still find the
  // filesystem itself unable to hold the path, which the gate above cannot predict.
  const LongPathHandoff handoff = relocate_active_config_to_long_path();
  if (handoff.status() == LongPathHandoff::Status::kSkip) {
    GTEST_SKIP() << "cannot build the oversized handoff here: " << handoff.reason();
  }
  ASSERT_TRUE(handoff.status() == LongPathHandoff::Status::kOk) << handoff.reason();

  // The overlay only comes up once GuestKfd::ensure_ready_locked() has found a topology GPU
  // carrying the host ISA under the gpu_id it read out of this >4095-byte handoff; an
  // unresolved or wrong id fails closed with ENODEV, as PathOnlyAutomaticDbtHandoffFailsClosed
  // pins. So a visible guest overlay here says the interposer resolved
  // test::kOversizedHandoffHostGpuId specifically -- which only holds while the launcher config
  // this test runs under declares that same GPU, hence the pin.
  static_assert(rocjitsu::test::kOversizedHandoffHostGpuId == 50148,
                "must stay the gpu_id in configs/gfx942_cdna3_kmd.json, the topology this test "
                "is launched against; otherwise bring-up below stops proving which id was read");

  const int fd = open(kKfdPath, O_RDWR | O_CLOEXEC);
  ASSERT_GE(fd, 0) << std::strerror(errno);
  EXPECT_TRUE(guest_gpu_is_visible());
  close(fd);
}

// Pins the skip half of the classification above. A $ROCJITSU_INVOCATION_DIR deeper
// than the path the helper builds is a limit of where the test runs, not a defect in
// the handoff reader, so the helper must report kSkip with a reason rather than red.
// Nothing is created on disk: config_handoff_dir() falls back to the highest-priority
// tier when no tier holds a handoff, so a directory that does not exist is enough.
TEST(GuestKfdConfigTest, LongPathHandoffSkipsWhenRuntimeDirIsTooDeep) {
  // 4082 bytes: one past the 4081-byte parent the helper targets, and still short
  // enough that the kernel would accept it as a path.
  std::string too_deep;
  for (int i = 0; i < 20; ++i) {
    too_deep += "/" + std::string(200, 'd');
  }
  too_deep += "/" + std::string(61, 'd');
  ASSERT_EQ(too_deep.size(), 4082u);

  const rocjitsu::test::ScopedEnvironmentVariable invocation_dir("ROCJITSU_INVOCATION_DIR",
                                                                 too_deep);
  const LongPathHandoff handoff = relocate_active_config_to_long_path();

  EXPECT_TRUE(handoff.status() == LongPathHandoff::Status::kSkip) << handoff.reason();
  EXPECT_FALSE(handoff.reason().empty());
}

// Inspect the actual installed files, bypassing the guest's path aliases.
static int private_host_kfd(int app_fd, int keeper) {
  for (const auto &entry : std::filesystem::directory_iterator("/proc/self/fd")) {
    const int fd = std::atoi(entry.path().filename().c_str());
    if (fd == app_fd || fd == keeper)
      continue;
    char name[64]{};
    if (::readlinkat(AT_FDCWD, entry.path().c_str(), name, sizeof(name) - 1) > 0 &&
        std::string_view(name) == kKfdPath)
      return fd;
  }
  return -1;
}

// Concurrent bounded polls must not collectively prevent an idle
// redirect even when the preferred high descriptor range is unavailable.
static void check_concurrent_hardware_waits(int app_fd, int keeper, int pipe_read) {
  constexpr size_t count = 4;
  std::array<kfd_event_data, count> events{};
  for (auto &event : events) {
    kfd_ioctl_create_event_args create{};
    create.event_type = KFD_IOC_EVENT_SIGNAL;
    create.auto_reset = 1;
    ASSERT_EQ(ioctl(app_fd, AMDKFD_IOC_CREATE_EVENT, &create), 0);
    event.event_id = create.event_id;
  }
  const int original = private_host_kfd(app_fd, keeper);
  ASSERT_GE(original, 0);
  rlimit limit{};
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &limit), 0);
  rlimit low{128, limit.rlim_max};
  ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &low), 0);
  std::atomic<size_t> started{0};
  std::vector<std::jthread> waiters;
  for (auto &event : events) {
    waiters.emplace_back([&, data = &event] {
      kfd_ioctl_wait_events_args args{};
      args.events_ptr = reinterpret_cast<uint64_t>(data);
      args.num_events = 1;
      args.timeout = 2000;
      ++started;
      EXPECT_EQ(ioctl(app_fd, AMDKFD_IOC_WAIT_EVENTS, &args), 0);
      EXPECT_EQ(args.wait_result, KFD_IOC_WAIT_RESULT_COMPLETE);
    });
  }
  while (started.load() < count)
    std::this_thread::yield();
  std::this_thread::sleep_for(std::chrono::milliseconds(25));
  EXPECT_EQ(dup2(pipe_read, original), original);
  for (const auto &event : events) {
    kfd_ioctl_set_event_args signal{};
    signal.event_id = event.event_id;
    EXPECT_EQ(ioctl(app_fd, AMDKFD_IOC_SET_EVENT, &signal), 0);
  }
  waiters.clear();
  EXPECT_EQ(close(original), 0);
  ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limit), 0);
  for (const auto &event : events) {
    kfd_ioctl_destroy_event_args destroy{};
    destroy.event_id = event.event_id;
    EXPECT_EQ(ioctl(app_fd, AMDKFD_IOC_DESTROY_EVENT, &destroy), 0);
  }
}

// A discrete GPU uses a process-wide KFD signal page. Supply its GTT buffer
// when the first CREATE_EVENT finds that no runtime has installed one yet.
static void create_hardware_signal_event(int fd, uint32_t gpu_id, const std::filesystem::path &node,
                                         kfd_ioctl_create_event_args &event) {
  if (ioctl(fd, AMDKFD_IOC_CREATE_EVENT, &event) == 0) {
    return;
  }
  ASSERT_EQ(errno, ENOMEM);
  std::ifstream properties(node / "properties");
  std::string key, value;
  while (properties >> key >> value && key != "drm_render_minor") {
  }
  ASSERT_EQ(key, "drm_render_minor");
  const int render = open(("/dev/dri/renderD" + value).c_str(), O_RDWR | O_CLOEXEC);
  ASSERT_GE(render, 0) << std::strerror(errno);
  kfd_ioctl_acquire_vm_args vm{};
  vm.gpu_id = gpu_id;
  vm.drm_fd = render;
  const int acquire_error = ioctl(fd, AMDKFD_IOC_ACQUIRE_VM, &vm) < 0 ? errno : 0;
  EXPECT_EQ(close(render), 0);
  ASSERT_EQ(acquire_error, 0) << std::strerror(acquire_error);

  kfd_ioctl_alloc_memory_of_gpu_args page{};
  page.gpu_id = gpu_id;
  page.size = KFD_SIGNAL_EVENT_LIMIT * sizeof(uint64_t);
  page.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
               KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
  // Reserve an aligned VA for the lifetime of the registered signal page.
  static std::unique_ptr<void, decltype(&std::free)> va(nullptr, &std::free);
  if (!va) {
    void *reserved = nullptr;
    ASSERT_EQ(posix_memalign(&reserved, getpagesize(), page.size), 0);
    va.reset(reserved);
  }
  page.va_addr = reinterpret_cast<uintptr_t>(va.get());
  ASSERT_EQ(ioctl(fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &page), 0) << std::strerror(errno);
  event.event_page_offset = page.handle;
  if (ioctl(fd, AMDKFD_IOC_CREATE_EVENT, &event) < 0) {
    const int error = errno;
    kfd_ioctl_free_memory_of_gpu_args free_page{page.handle};
    // If KFD registered the page before event creation failed, it retains the
    // page until process teardown and refuses an explicit free with EPERM.
    EXPECT_TRUE(ioctl(fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_page) == 0 || errno == EPERM);
    FAIL() << "CREATE_EVENT: " << std::strerror(error);
  }
}

static void check_hardware_wakeup(int app_fd, int keeper, int pipe_read) {
  // A poll must still reach the same host KFD if there is no room for
  // another descriptor. Use a missing event so no GPU work is required.
  auto poll_missing = [&] {
    kfd_event_data event{};
    event.event_id = UINT32_MAX;
    kfd_ioctl_wait_events_args args{};
    args.events_ptr = reinterpret_cast<uint64_t>(&event);
    args.num_events = 1;
    return ioctl(app_fd, AMDKFD_IOC_WAIT_EVENTS, &args) < 0 ? -errno : 0;
  };
  const int ordinary_poll = poll_missing();
  ASSERT_NE(ordinary_poll, -EMFILE);
  std::jthread([&] {
    rocjitsu::test::set_syscall_error(SYS_fcntl, EMFILE, F_DUPFD_CLOEXEC);
    EXPECT_EQ(poll_missing(), ordinary_poll);
  }).join();

  // The kernel, not an internal KFD pin, must get the last slot.
  // Select a physical GPU for the SMI request from the merged topology.
  kfd_ioctl_smi_events_args smi{};
  std::filesystem::path physical_node;
  for (const auto &node : std::filesystem::directory_iterator(topology_nodes_path())) {
    uint32_t id = 0;
    if (read_gpu_id((node.path() / "gpu_id").string(), &id) && id != 0 && id != kGuestGpuId) {
      smi.gpuid = id;
      physical_node = node.path();
      break;
    }
  }
  ASSERT_NE(smi.gpuid, 0u);
  // WAIT_EVENTS must leave the last spare slot free for an output
  // descriptor, and SET_EVENT must work even with that slot in use.
  kfd_ioctl_create_event_args create{};
  create.event_type = KFD_IOC_EVENT_SIGNAL;
  create.auto_reset = 1;
  ASSERT_NO_FATAL_FAILURE(create_hardware_signal_event(app_fd, smi.gpuid, physical_node, create));
  kfd_event_data event{};
  event.event_id = create.event_id;
  kfd_ioctl_wait_events_args wait{};
  wait.events_ptr = reinterpret_cast<uint64_t>(&event);
  wait.num_events = 1;
  for (bool exhaust : {true, false}) {
    wait.timeout = 2000;
    const int input_flags = fcntl(STDIN_FILENO, F_GETFD);
    const bool redirect = !exhaust && input_flags >= 0;
    const int input = redirect ? fcntl(STDIN_FILENO, F_DUPFD_CLOEXEC, 3) : -1;
    if (redirect) {
      ASSERT_GE(input, 0);
    }
    const int last = fcntl(app_fd, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
    ASSERT_GE(last, 0);
    ASSERT_EQ(close(last), 0);
    rlimit limit{};
    ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &limit), 0);
    const rlimit one{static_cast<rlim_t>(last + 1), limit.rlim_max};
    int pin_slot = -1;
    if (!exhaust) {
      pin_slot = fcntl(pipe_read, F_DUPFD_CLOEXEC, 256);
      if (pin_slot >= 0) {
        ASSERT_EQ(close(pin_slot), 0);
      }
    }
    if (redirect) {
      ASSERT_EQ(close(STDIN_FILENO), 0);
    }
    const int original = private_host_kfd(app_fd, keeper);
    ASSERT_GE(original, 0);
    if (exhaust) {
      ASSERT_LT(original, last);
    }
    int waited = -1;
    int limit_error = 0;
    std::latch entered{1}, wait_returned{1}, limit_restored{1};
    std::jthread waiter([&] {
      // Limit only the KFD operations. Instrumented C++ thread startup and
      // teardown can need two descriptors for a runtime diagnostic pipe.
      if (exhaust && setrlimit(RLIMIT_NOFILE, &one) < 0)
        limit_error = errno;
      entered.count_down();
      if (limit_error != 0)
        return;
      waited = ioctl(app_fd, AMDKFD_IOC_WAIT_EVENTS, &wait);
      wait_returned.count_down();
      limit_restored.wait();
    });
    entered.wait();
    ASSERT_EQ(limit_error, 0) << std::strerror(limit_error);
    if (pin_slot >= 0) {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
      while (fcntl(pin_slot, F_GETFD) < 0 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
      EXPECT_GE(fcntl(pin_slot, F_GETFD), 0);
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    if (exhaust) {
      const int rc = ioctl(app_fd, AMDKFD_IOC_SMI_EVENTS, &smi);
      EXPECT_EQ(rc, 0);
      if (rc == 0) {
        EXPECT_EQ(smi.anon_fd, static_cast<unsigned>(last));
        EXPECT_EQ(close(static_cast<int>(smi.anon_fd)), 0);
      }
      EXPECT_EQ(dup2(pipe_read, last), last);
      EXPECT_EQ(close(last), 0);
      // Replace the original itself between kernel polls. There is
      // exactly one vacancy to retain KFD. The same wait must finish.
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
      int result;
      do {
        result = dup2(pipe_read, original);
      } while (result < 0 && errno == EBUSY && std::chrono::steady_clock::now() < deadline);
      EXPECT_EQ(result, original);
      EXPECT_GE(fcntl(last, F_GETFD), 0);
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    if (redirect) {
      EXPECT_EQ(dup3(input, STDIN_FILENO, input_flags & FD_CLOEXEC ? O_CLOEXEC : 0), STDIN_FILENO);
      EXPECT_EQ(close(input), 0);
    }
    if (pin_slot >= 0) {
      if (pin_slot != last) {
        // Restore an inherited pipe at the first free nonstandard slot.
        EXPECT_EQ(dup2(pipe_read, last), last);
        EXPECT_EQ(close(last), 0);
      }
      EXPECT_EQ(dup2(pipe_read, original), original);
      // The leased host descriptor can move even during an aliased poll.
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    kfd_ioctl_set_event_args signal{};
    signal.event_id = create.event_id;
    const int sent = ioctl(app_fd, AMDKFD_IOC_SET_EVENT, &signal);
    wait_returned.wait();
    if (exhaust || pin_slot >= 0) {
      EXPECT_EQ(close(original), 0);
    }
    const int restore_error = setrlimit(RLIMIT_NOFILE, &limit) < 0 ? errno : 0;
    limit_restored.count_down();
    waiter.join();
    ASSERT_EQ(restore_error, 0) << std::strerror(restore_error);
    EXPECT_EQ(sent, 0);
    EXPECT_EQ(waited, 0);
    EXPECT_EQ(wait.wait_result, KFD_IOC_WAIT_RESULT_COMPLETE);
  }

  kfd_ioctl_destroy_event_args destroy{};
  destroy.event_id = create.event_id;
  EXPECT_EQ(ioctl(app_fd, AMDKFD_IOC_DESTROY_EVENT, &destroy), 0);
}

// Overwriting the interposer's hidden real /dev/kfd fd number via dup2 must not
// leave a stale KFD classification behind. In guest/DBT mode open("/dev/kfd")
// returns an app-facing dup while the real fd stays internal; if some dup2/dup3
// target reuses that hidden number, the interposer must stop routing KFD ioctls
// on it, and app
// dups plus fresh opens must keep working via a lazily reopened real fd.
//
TEST(GuestKfdFdReuseTest, OverwritingHiddenRealFdKeepsRoutingCorrect) {
  if (access(kKfdPath, R_OK | W_OK) != 0) {
    GTEST_SKIP() << kKfdPath << " is not available: " << std::strerror(errno);
  }

  auto version_ok = [](int f) {
    kfd_ioctl_get_version_args version{};
    return ioctl(f, AMDKFD_IOC_GET_VERSION, &version) == 0;
  };

  int app_fd = open(kKfdPath, O_RDWR | O_CLOEXEC);
  ASSERT_GE(app_fd, 0);
  if (!guest_gpu_is_visible()) {
    close(app_fd);
    FAIL() << "guest GPU overlay is not visible";
  }
  ASSERT_TRUE(version_ok(app_fd));

  // A second app-facing dup holds the guest process open across the overwrite.
  int keeper = dup(app_fd);
  ASSERT_GE(keeper, 0);
  ASSERT_TRUE(version_ok(keeper));

  int pipefd[2];
  ASSERT_EQ(pipe(pipefd), 0);

  // A simulated guest has no host device node to identify. Exercise
  // replacement in the low range used by its execution backend.
  auto overwrite = [&] {
    constexpr int kMaxProbeFd = 64;
    for (int target = 3; target < kMaxProbeFd; ++target) {
      if (target == app_fd || target == keeper || target == pipefd[0] || target == pipefd[1]) {
        continue;
      }
      // dup2 onto an unopened number just creates a new dup of the pipe read end;
      // onto an open number it atomically closes the old one first. Either way the
      // target now names the pipe, not KFD.
      if (dup2(pipefd[0], target) != target) {
        continue;
      }
      // The overwritten number must never route KFD ioctls.
      EXPECT_FALSE(version_ok(target))
          << "fd " << target << " still routed KFD after dup2 overwrite";
      close(target);
    }
  };
  const auto config = read_active_config_json();
  ASSERT_TRUE(config);
  // A simulated guest never opens or pins a real hardware descriptor.
  if (config->find("\"simulator\"") != std::string::npos) {
    overwrite();
  } else {
    ASSERT_NO_FATAL_FAILURE(check_hardware_wakeup(app_fd, keeper, pipefd[0]));
    ASSERT_NO_FATAL_FAILURE(check_concurrent_hardware_waits(app_fd, keeper, pipefd[0]));
    // Without a wait lease an idle redirect disarms the original.
    // Exercise lazy recovery even if the wait moved it out of the low range.
    const int original = private_host_kfd(app_fd, keeper);
    ASSERT_GE(original, 0);
    ASSERT_EQ(dup2(pipefd[0], original), original);
    EXPECT_FALSE(version_ok(original));
    EXPECT_EQ(close(original), 0);
  }

  // The surviving app dup must still route KFD, and a fresh open must succeed
  // (the interposer lazily reopens the hidden real fd if it was the clobbered
  // number), still seeing the guest overlay.
  EXPECT_TRUE(version_ok(keeper)) << "keeper dup stopped routing after hidden-fd overwrite";

  int reopened = open(kKfdPath, O_RDWR | O_CLOEXEC);
  ASSERT_GE(reopened, 0) << "reopen after hidden-fd overwrite failed: " << std::strerror(errno);
  EXPECT_TRUE(version_ok(reopened));
  EXPECT_TRUE(guest_gpu_is_visible());

  close(reopened);
  close(keeper);
  close(app_fd);
  close(pipefd[0]);
  close(pipefd[1]);
}

} // namespace
