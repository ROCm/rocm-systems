// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file interposer_dup_test.cpp
/// @brief LD_PRELOAD regression tests for KFD/DRM descriptor bookkeeping,
///        device discovery, GEM/PRIME mappings, DRM timelines, and PM4 dispatch.
///
/// @details These run with librocjitsu.so preloaded (see the ENVIRONMENT set in
/// tests/CMakeLists.txt) so that open("/dev/kfd") is serviced by the simulated
/// KFD driver. AMDKFD_IOC_GET_VERSION is used purely as a routing probe: it
/// succeeds (returns 0 and fills the version) only when the fd is routed to a
/// KFD backend, and fails when the fd falls through to the real (non-KFD)
/// descriptor. The SimulatedDriver-level unit tests (KfdIoctlTest) cannot catch
/// these because they exercise the driver object directly, bypassing the fd
/// tracking that lives in the interposer.

#include "scoped_temp.h"
#include "syscall_error_filter.h"

#include "rocjitsu/base/rj_compiler.h"
RJ_DIAGNOSTIC_PUSH
RJ_DIAGNOSTIC_IGNORE_PEDANTIC
// Use the checked-in UAPI because older system libdrm headers do not expose the
// GEM_VA timeline fields exercised by these tests.
#include "uapi/linux/kfd_ioctl.h"
#include <uapi/linux/drm/amdgpu_drm.h>
#include <uapi/linux/drm/drm.h>
RJ_DIAGNOSTIC_POP

#include "rocjitsu/kmd/linux/linux_kfd.h"
#include "rocjitsu/kmd/linux/rpc.h"
#include "rocjitsu/kmd/linux/syscall_compat.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <cerrno>
#include <chrono>
#include <climits>
#include <csignal>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <semaphore>
#if defined(__GLIBC__)
#include <gnu/libc-version.h>
#endif
#include <fstream>
#include <future>
#include <linux/futex.h>
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#endif
#include <linux/memfd.h>
#include <linux/sync_file.h>
#include <memory>
#include <netinet/in.h>
#include <optional>
#include <poll.h>
#include <spawn.h>
#include <sstream>
#include <string>
#include <sys/eventfd.h>
#include <sys/file.h>
#include <sys/inotify.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <sys/resource.h>
#include <sys/shm.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <sys/vfs.h>
#include <sys/wait.h>
#include <thread>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {
struct RandomPause {
  std::atomic<bool> entered{false};
  std::atomic<bool> resume{false};
};
thread_local RandomPause *random_pause = nullptr;
} // namespace

// Pause only the explicitly armed IPC export thread, leaving normal callers
// unchanged. This controls the first-tag/export ordering without timing sleeps.
extern "C" __attribute__((visibility("default"))) ssize_t getrandom(void *buffer, size_t size,
                                                                    unsigned flags) {
  if (random_pause) {
    random_pause->entered.store(true);
    while (!random_pause->resume.load()) {
      std::this_thread::yield();
    }
  }
  return syscall(SYS_getrandom, buffer, size, flags);
}

extern char **environ;

namespace {

// Issue AMDKFD_IOC_GET_VERSION on fd. Returns true if the fd routed to a KFD
// backend (ioctl succeeded and reported the expected major version).
bool kfd_version_ok(int fd) {
  kfd_ioctl_get_version_args args{};
  int rc = ioctl(fd, AMDKFD_IOC_GET_VERSION, &args);
  return rc == 0 && args.major_version == KFD_IOCTL_MAJOR_VERSION;
}

int open_kfd() { return open("/dev/kfd", O_RDWR | O_CLOEXEC); }

bool read_gpu_id(uint32_t &gpu_id, uint32_t node = 1) {
  std::ifstream gpu_id_file("/sys/class/kfd/kfd/topology/nodes/" + std::to_string(node) +
                            "/gpu_id");
  return static_cast<bool>(gpu_id_file >> gpu_id);
}

void noop_signal_handler(int) {}

} // namespace

namespace {
uint32_t configured_drm_render_minor(uint32_t node = 1);
int open_drm_render(uint32_t node = 1);
int make_sized_memfd(size_t size);
int gem_close(int drm_fd, uint32_t handle);
unsigned long DRM_AMDGPU_GEM_VA_request();

struct DescriptorLimitGuard {
  rlimit original{};
  std::vector<int> descriptors;
  ~DescriptorLimitGuard() {
    setrlimit(RLIMIT_NOFILE, &original);
    for (int fd : descriptors) {
      syscall(SYS_close, fd);
    }
  }
};

class RestoreLimit {
public:
  explicit RestoreLimit(struct rlimit value) : value_(value) {}
  ~RestoreLimit() { EXPECT_EQ(setrlimit(RLIMIT_NOFILE, &value_), 0); }
  RestoreLimit(const RestoreLimit &) = delete;
  RestoreLimit &operator=(const RestoreLimit &) = delete;

private:
  struct rlimit value_;
};

// Keep buffered bytes on a FILE whose numeric descriptor is vacant.
// fflush(nullptr) will try to write through that number again.
struct VacantOutput {
  int saved = fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, 3);
  FILE *pending = nullptr;
  bool prepare() {
    if (saved < 0 || fflush(stdout) != 0) {
      return false;
    }
    pending = fdopen(STDOUT_FILENO, "w");
    return pending && setvbuf(pending, nullptr, _IOFBF, 4096) == 0 &&
           fputs("APP DATA", pending) >= 0 && close(STDOUT_FILENO) == 0;
  }
  ~VacantOutput() {
    if (pending) {
      EXPECT_EQ(fclose(pending), EOF);
      EXPECT_EQ(errno, EBADF);
    }
    if (saved >= 0) {
      EXPECT_EQ(dup2(saved, STDOUT_FILENO), STDOUT_FILENO);
      EXPECT_EQ(close(saved), 0);
    }
  }
};

void check_stale_notifier(int kfd, int stale) {
  kfd_runtime_info info{};
  kfd_ioctl_dbg_trap_args args{};
  args.pid = static_cast<uint32_t>(getpid());
  args.op = KFD_IOC_DBG_TRAP_ENABLE;
  args.enable.dbg_fd = stale;
  args.enable.rinfo_ptr = reinterpret_cast<uint64_t>(&info);
  args.enable.rinfo_size = sizeof(info);
  EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_DBG_TRAP, &args), -1);
  EXPECT_EQ(errno, EBADF);
  EXPECT_EQ(static_cast<int>(args.enable.dbg_fd), stale);
}

void check_vram_flush(int kfd, bool relocate) {
  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  ASSERT_TRUE(read_gpu_id(alloc.gpu_id));
  alloc.size = 4096;
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  const int source = open("/dev/null", O_RDONLY | O_CLOEXEC);
  ASSERT_GE(source, 0);
  int target = -1;
  if (relocate) {
    target = fcntl(source, F_DUPFD_CLOEXEC, 4096);
    ASSERT_GE(target, 0);
    ASSERT_EQ(close(target), 0);
  }
  {
    VacantOutput output;
    ASSERT_TRUE(output.prepare());
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    auto *view =
        static_cast<uint64_t *>(mmap(nullptr, alloc.size, PROT_READ | PROT_WRITE, MAP_SHARED, kfd,
                                     static_cast<off_t>(alloc.mmap_offset)));
    ASSERT_NE(view, MAP_FAILED);
    *view = 0x12345678;
    check_stale_notifier(kfd, STDOUT_FILENO);
    if (relocate) {
      ASSERT_GE(fcntl(target, F_GETFD), 0);
      struct rlimit limit {};
      ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &limit), 0);
      RestoreLimit restore{limit};
      limit.rlim_cur = static_cast<rlim_t>(target + 1);
      ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limit), 0);
      ASSERT_EQ(dup2(source, target), target);
    }
    EXPECT_EQ(fflush(nullptr), EOF);
    EXPECT_EQ(*view, 0x12345678u);
    EXPECT_EQ(munmap(view, alloc.size), 0);
    kfd_ioctl_free_memory_of_gpu_args freed{};
    freed.handle = alloc.handle;
    EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  }
  if (target >= 0) {
    EXPECT_EQ(close(target), 0);
  }
  EXPECT_EQ(close(source), 0);
}

enum class HiddenBacking { Events, Allocation, Doorbell };

void check_hidden_backing_after_dup(HiddenBacking kind, bool use_dup3) {
  constexpr rlim_t kTestNofileLimit = 8192;
  constexpr int kOrdinaryFdLimit = 4096;
  struct rlimit limit {};
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &limit), 0);
  if (limit.rlim_max < kTestNofileLimit) {
    GTEST_SKIP() << "the driver backing descriptor range is unavailable";
  }
  RestoreLimit restore{limit};
  limit.rlim_cur = std::max(limit.rlim_cur, kTestNofileLimit);
  ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limit), 0);

  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));
  int source = open("/dev/zero", O_RDONLY | O_CLOEXEC);
  ASSERT_GE(source, 0);
  // Leave an ordinary low slot free before creating the hidden backing. Keeping
  // the fresh memfd in that slot makes the later dup overwrite driver state.
  int target = dup(source);
  ASSERT_GE(target, 0);
  ASSERT_LT(target, kOrdinaryFdLimit);
  ASSERT_EQ(close(target), 0);

  // Exercise both the preferred high backing and the low fallback.
  // For the latter, redirect the actual backing, wherever it landed.
  const bool low = use_dup3 && kind != HiddenBacking::Allocation;
  std::array<bool, 1024> occupied{};
  if (low) {
    limit.rlim_cur = occupied.size();
    ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limit), 0);
    for (int fd = 0; fd < static_cast<int>(occupied.size()); ++fd) {
      occupied[fd] = syscall(SYS_fcntl, fd, F_GETFD) >= 0;
    }
  }
  constexpr size_t kBytes = 4096;
  uint64_t offset = uint64_t{2} << 62;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  if (kind == HiddenBacking::Allocation) {
    allocation.size = kBytes;
    allocation.gpu_id = gpu_id;
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    offset = allocation.mmap_offset;
  } else if (kind == HiddenBacking::Doorbell) {
    offset = (uint64_t{3} << 62) | (static_cast<uint64_t>(gpu_id) << 46);
  }
  void *mapping =
      mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED, kfd, static_cast<off_t>(offset));
  ASSERT_NE(mapping, MAP_FAILED);
  constexpr uint64_t kMarker = 0x12345678;
  static_cast<uint64_t *>(mapping)[8] = kMarker;

  if (low) {
    target = -1;
    for (int fd = 0; fd < static_cast<int>(occupied.size()); ++fd) {
      if (!occupied[fd] && syscall(SYS_fcntl, fd, F_GETFD) >= 0) {
        ASSERT_EQ(target, -1) << "expected a single persistent backing";
        target = fd;
      }
    }
    ASSERT_GE(target, 0);
  }
  ASSERT_EQ(use_dup3 ? dup3(source, target, O_CLOEXEC) : dup2(source, target), target);
  void *remapped =
      mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED, kfd, static_cast<off_t>(offset));
  ASSERT_NE(remapped, MAP_FAILED) << "dup replaced the hidden backing";
  EXPECT_EQ(static_cast<uint64_t *>(remapped)[8], kMarker);
  ASSERT_EQ(close(target), 0);
  errno = 0;
  EXPECT_EQ(syscall(SYS_fcntl, target, F_GETFD), -1);
  EXPECT_EQ(errno, EBADF) << "driver ownership swallowed the replacement's close";

  ASSERT_EQ(use_dup3 ? dup3(source, target, O_CLOEXEC) : dup2(source, target), target);
  if (use_dup3 && kind == HiddenBacking::Allocation) {
    check_vram_flush(kfd, true);
  }
  // Doorbell views remain live until KFD teardown stops the poller.
  if (kind != HiddenBacking::Doorbell) {
    EXPECT_EQ(munmap(remapped, kBytes), 0);
    EXPECT_EQ(munmap(mapping, kBytes), 0);
  }
  if (kind == HiddenBacking::Allocation) {
    kfd_ioctl_free_memory_of_gpu_args free_args{};
    free_args.handle = allocation.handle;
    EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args), 0);
  }
  EXPECT_EQ(close(kfd), 0);
  EXPECT_GE(syscall(SYS_fcntl, target, F_GETFD), 0)
      << "driver cleanup closed the application's replacement";
  EXPECT_EQ(close(target), 0);
  EXPECT_EQ(close(source), 0);
}
} // namespace

TEST(InterposerDupTest, ConstructorPreservesDescriptorLimit) {
  struct rlimit original {};
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &original), 0);
  constexpr char kExpectedLimitEnv[] = "RJ_TEST_INITIAL_NOFILE";
  if (const char *expected = getenv(kExpectedLimitEnv)) {
    EXPECT_EQ(original.rlim_cur, std::strtoul(expected, nullptr, 10));
    return;
  }
  RestoreLimit restore{original};
  // Exec resets the descriptor table and reloads the interposer. Check the
  // application-visible soft limit before opening KFD can raise it itself.
  for (rlim_t limit : {64, 1024, 4096, 65536}) {
    if (limit > original.rlim_max) {
      continue;
    }
    struct rlimit limited = original;
    limited.rlim_cur = limit;
    ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limited), 0);
    std::string expected = std::string(kExpectedLimitEnv) + "=" + std::to_string(limit);
    std::vector<char *> environment;
    for (char **entry = environ; *entry; ++entry) {
      environment.push_back(*entry);
    }
    environment.push_back(expected.data());
    environment.push_back(nullptr);
    char executable[] = "/proc/self/exe";
    char filter[] = "--gtest_filter=InterposerDupTest.ConstructorPreservesDescriptorLimit";
    char *arguments[] = {executable, filter, nullptr};
    pid_t child = -1;
    ASSERT_EQ(posix_spawn(&child, executable, nullptr, nullptr, arguments, environment.data()), 0);
    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0) << "initial descriptor limit " << limit;
  }
}

TEST(InterposerDupTest, ConstructorPreparesTopologyBeforeFileLimitDrops) {
  // Re-exec with LD_PRELOAD so initialization precedes the hard limit drop.
  // A fork-only child would discard its parent's keeper lease.
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  ASSERT_EXIT(
      {
        const rlimit zero{};
        uint32_t gpu_id = 0;
        _exit(setrlimit(RLIMIT_FSIZE, &zero) == 0 && read_gpu_id(gpu_id) && gpu_id != 0 ? 0 : 1);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST(InterposerDupTest, RedirectOverIdleDebuggerIdentityKeepsSessionLive) {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  const int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);
  const int saved = fcntl(STDIN_FILENO, F_DUPFD_CLOEXEC, 3);
  ASSERT_GE(saved, 0);
  kfd_runtime_info info{};
  kfd_ioctl_dbg_trap_args args{};
  args.pid = static_cast<uint32_t>(getpid());
  args.op = KFD_IOC_DBG_TRAP_ENABLE;
  args.enable.dbg_fd = notifier;
  args.enable.rinfo_ptr = reinterpret_cast<uint64_t>(&info);
  args.enable.rinfo_size = sizeof(info);
  ASSERT_EQ(close(STDIN_FILENO), 0);
  const int enabled = ioctl(kfd, AMDKFD_IOC_DBG_TRAP, &args);
  EXPECT_EQ(fcntl(STDIN_FILENO, F_GETFD), -1);
  EXPECT_EQ(dup2(saved, STDIN_FILENO), STDIN_FILENO);
  ASSERT_EQ(enabled, 0);
  EXPECT_EQ(args.enable.dbg_fd, static_cast<unsigned>(notifier));
  std::vector<int> identities;
  for (int fd = 3; fd < 256; ++fd) {
    const auto path = "/proc/self/fd/" + std::to_string(fd);
    char name[64]{};
    if (syscall(SYS_readlink, path.c_str(), name, sizeof(name) - 1) > 0 &&
        std::strcmp(name, "anon_inode:[pidfd]") == 0) {
      identities.push_back(fd);
    }
  }
  ASSERT_FALSE(identities.empty());
  for (int fd : identities) {
    EXPECT_EQ(dup2(saved, fd), fd);
  }
  args = {};
  args.pid = static_cast<uint32_t>(getpid());
  args.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_DBG_TRAP, &args), -1);
  EXPECT_EQ(errno, EAGAIN) << "a live session with no events";
  args.op = KFD_IOC_DBG_TRAP_DISABLE;
  EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_DBG_TRAP, &args), 0);
  EXPECT_EQ(close(kfd), 0);
  EXPECT_GE(fcntl(STDIN_FILENO, F_GETFD), 0);
  for (int fd : identities) {
    EXPECT_EQ(close(fd), 0);
  }
  EXPECT_EQ(close(saved), 0);
  EXPECT_EQ(close(notifier), 0);
}

TEST(InterposerDupTest, Dup2PreservesHiddenEventBacking) {
  check_hidden_backing_after_dup(HiddenBacking::Events, false);
}

TEST(InterposerDupTest, Dup3PreservesHiddenEventBacking) {
  check_hidden_backing_after_dup(HiddenBacking::Events, true);
}

TEST(InterposerDupTest, Dup2PreservesHiddenAllocationBacking) {
  check_hidden_backing_after_dup(HiddenBacking::Allocation, false);
}

TEST(InterposerDupTest, Dup3PreservesHiddenAllocationBacking) {
  check_hidden_backing_after_dup(HiddenBacking::Allocation, true);
}

TEST(InterposerDupTest, TrackedMunmapFailureUsesLibcErrno) {
  constexpr size_t kBytes = 4096;
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  uint32_t gpu_id = 0;
  {
    std::ifstream gpu_id_file("/sys/class/kfd/kfd/topology/nodes/1/gpu_id");
    ASSERT_TRUE(gpu_id_file >> gpu_id);
  }
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = gpu_id;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  void *mapping = mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED, kfd,
                       static_cast<off_t>(allocation.mmap_offset));
  ASSERT_NE(mapping, MAP_FAILED);

  errno = 0;
  EXPECT_EQ(munmap(mapping, 0), -1);
  EXPECT_EQ(errno, EINVAL);
  // A rejected length must leave the recorded CPU mapping available.
  static_cast<uint32_t *>(mapping)[0] = 0x12345678;
  EXPECT_EQ(static_cast<uint32_t *>(mapping)[0], 0x12345678u);

  EXPECT_EQ(munmap(mapping, kBytes), 0);
  kfd_ioctl_free_memory_of_gpu_args free_args{};
  free_args.handle = allocation.handle;
  EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, BareRemapsPreserveDoorbellViews) {
  rocjitsu::test::close_inherited_test_log();
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));
  const long page_size = sysconf(_SC_PAGESIZE);
  ASSERT_GT(page_size, 0);
  const auto page = static_cast<size_t>(page_size);
  constexpr int rw = PROT_READ | PROT_WRITE;
  constexpr int anon = MAP_PRIVATE | MAP_ANONYMOUS;
  constexpr size_t alignment = 2 * 1024 * 1024;
  const size_t size = 3 * alignment;
  auto *area = mmap(nullptr, size, rw, anon, -1, 0);
  ASSERT_NE(area, MAP_FAILED);
  auto *base = reinterpret_cast<unsigned char *>(
      (reinterpret_cast<uintptr_t>(area) + alignment - 1) & ~(alignment - 1));
  auto *view = base + page;
  auto *other = base + 2 * page;
  const auto offset = static_cast<off_t>((uint64_t{3} << 62) | (uint64_t{gpu_id} << 46));
  ASSERT_EQ(mmap(view, page, rw, MAP_SHARED | MAP_FIXED, kfd, offset), view);
  *view = 17;
  *other = 29;

  // A page-equivalent remap can stay put. Moving or cloning the view cannot.
  ASSERT_EQ(mremap(view, page, page, 0), view);
  ASSERT_EQ(mremap(view, page - 1, page, MREMAP_MAYMOVE), view);
  constexpr int move = MREMAP_FIXED | MREMAP_MAYMOVE;
  ASSERT_EQ(mremap(view, page, page, move, other), MAP_FAILED);
  EXPECT_EQ(errno, EPERM);
  ASSERT_EQ(mremap(view, 0, page, MREMAP_MAYMOVE), MAP_FAILED);
  EXPECT_EQ(errno, EPERM);
#ifdef MREMAP_DONTUNMAP
  ASSERT_EQ(mremap(view, page, page, MREMAP_MAYMOVE | MREMAP_DONTUNMAP), MAP_FAILED);
  EXPECT_EQ(errno, EPERM);
#endif
  // A larger clone extends the file mapping without disturbing its neighbor.
  const int file = make_sized_memfd(2 * page);
  ASSERT_GE(file, 0);
  ASSERT_EQ(mmap(base, page, rw, MAP_SHARED | MAP_FIXED, file, 0), base);
  auto *clone = static_cast<unsigned char *>(mremap(base, 0, 2 * page, MREMAP_MAYMOVE));
  ASSERT_NE(clone, MAP_FAILED);
  clone[page] = 37;
  EXPECT_EQ(*view, 17);
  EXPECT_EQ(munmap(clone, 2 * page), 0);
  // Both the preflight and locked recheck need the page size for
  // an aligned VMA. Neither may consume the last public slot.
#ifndef RJ_TEST_UBSAN_VPTR
  const int segment = shmget(IPC_PRIVATE, alignment, 0600);
  ASSERT_GE(segment, 0);
  auto *shared = static_cast<int *>(shmat(segment, nullptr, 0));
  ASSERT_EQ(shmctl(segment, IPC_RMID, nullptr), 0);
  ASSERT_NE(shared, MAP_FAILED);
  *shared = 1234;
  const int saved = dup(STDIN_FILENO);
  ASSERT_GE(saved, 3);
  struct rlimit limit {};
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &limit), 0);
  ASSERT_EQ(close(STDIN_FILENO), 0);
  {
    RestoreLimit restore{limit};
    limit.rlim_cur = 3;
    EXPECT_EQ(setrlimit(RLIMIT_NOFILE, &limit), 0);
    for (bool text : {false, true}) {
      std::thread([&] {
        if (text) {
          rocjitsu::test::set_syscall_error(SYS_ioctl, ENOTTY);
        }
        auto *copy = static_cast<unsigned char *>(mremap(base, 0, 2 * page, MREMAP_MAYMOVE));
        ASSERT_NE(copy, MAP_FAILED);
        EXPECT_EQ(copy[page], 37);
        EXPECT_EQ(munmap(copy, 2 * page), 0);
        EXPECT_EQ(*view, 17);
      }).join();
    }
    auto *alias = static_cast<int *>(shmat(segment, base + alignment, SHM_REMAP));
    EXPECT_NE(alias, MAP_FAILED);
    if (alias != MAP_FAILED) {
      EXPECT_EQ(*alias, 1234);
    }
    EXPECT_EQ(shmdt(shared), 0);
    EXPECT_EQ(fcntl(STDIN_FILENO, F_GETFD), -1);
    EXPECT_EQ(errno, EBADF);
  }
  EXPECT_EQ(dup2(saved, STDIN_FILENO), STDIN_FILENO);
  EXPECT_EQ(close(saved), 0);
#endif
  EXPECT_EQ(close(file), 0);
  // Both destinations begin before the view and extend one byte into it.
  ASSERT_EQ(mremap(other, 2 * page, page + 1, move, base), MAP_FAILED);
  EXPECT_EQ(errno, EPERM);
  const int id = shmget(IPC_PRIVATE, page + 1, 0600);
  ASSERT_GE(id, 0);
  void *keep = shmat(id, nullptr, 0);
  ASSERT_EQ(shmctl(id, IPC_RMID, nullptr), 0);
  ASSERT_NE(keep, MAP_FAILED);
  ASSERT_EQ(shmat(id, base + 1, SHM_REMAP | SHM_RND), MAP_FAILED);
  EXPECT_EQ(errno, EPERM);
  EXPECT_EQ(shmdt(keep), 0);

  const int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  drm_amdgpu_gem_create create{};
  create.in.bo_size = page;
  create.in.alignment = page;
  create.in.domains = AMDGPU_GEM_DOMAIN_GTT;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_CREATE, &create), 0);
  drm_amdgpu_gem_mmap mapping{};
  mapping.in.handle = create.out.handle;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_MMAP, &mapping), 0);
  ASSERT_EQ(mmap(view, page, rw, MAP_SHARED | MAP_FIXED, drm, mapping.out.addr_ptr), MAP_FAILED);
  EXPECT_EQ(errno, EPERM);
  EXPECT_EQ(gem_close(drm, create.out.handle), 0);
  EXPECT_EQ(close(drm), 0);

  EXPECT_EQ(*view, 17);
  EXPECT_EQ(*other, 29);
  EXPECT_EQ(mprotect(view, page, rw), -1);
  EXPECT_EQ(errno, EPERM);
  // Ordinary fixed mmap has a driver path that retires the client view.
  ASSERT_EQ(mmap(view, page, rw, anon | MAP_FIXED, -1, 0), view);
  EXPECT_EQ(mprotect(view, page, rw), 0);
  EXPECT_EQ(munmap(area, size), 0);
  EXPECT_EQ(close(kfd), 0);
}

// Replace the caller's file immediately after the extent probe, before
// the host mmap. Use the raw syscall to avoid re-entering a driver lock.
namespace {
thread_local int swap_target = -1;
thread_local int swap_source = -1;
thread_local bool replace_mapping_pin = false;
} // namespace

extern "C" __attribute__((visibility("default"))) int fstatfs(int fd, struct statfs *fs) noexcept {
  const int result = static_cast<int>(syscall(SYS_fstatfs, fd, fs));
  if (result == 0 && std::exchange(replace_mapping_pin, false)) {
    EXPECT_EQ(dup2(swap_source, fd), -1);
    EXPECT_EQ(errno, EBUSY);
  }
  if (result == 0 && swap_target >= 0) {
    const int target = std::exchange(swap_target, -1);
    if (syscall(SYS_dup3, swap_source, target, O_CLOEXEC) < 0) {
      return -1;
    }
  }
  return result;
}

TEST(InterposerDupTest, FixedMappingPinsTheInspectedFile) {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  const size_t page = static_cast<size_t>(getpagesize());
  const int file = make_sized_memfd(page);
  const int other = make_sized_memfd(page);
  ASSERT_GE(file, 0);
  ASSERT_GE(other, 0);
  ASSERT_EQ(pwrite(file, "a", 1, 0), 1);
  ASSERT_EQ(pwrite(other, "b", 1, 0), 1);
  void *addr = mmap(nullptr, page, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(addr, MAP_FAILED);
  swap_source = other;
  swap_target = file;
  void *mapped = mmap(addr, page, PROT_READ, MAP_SHARED | MAP_FIXED, file, 0);
  ASSERT_EQ(std::exchange(swap_target, -1), -1);
  ASSERT_EQ(mapped, addr);
  EXPECT_EQ(*static_cast<char *>(mapped), 'a');
  char byte;
  ASSERT_EQ(pread(file, &byte, 1, 0), 1);
  EXPECT_EQ(byte, 'b');
  replace_mapping_pin = true;
  EXPECT_EQ(mmap(addr, page, PROT_READ, MAP_SHARED | MAP_FIXED, file, 0), addr);
  EXPECT_FALSE(std::exchange(replace_mapping_pin, false));
  EXPECT_EQ(*static_cast<char *>(addr), 'b');
  // The isolated table can still pin the file when dup fails.
  // Deny its identity check too. A failed replacement must leave
  // the old bytes mapped even when the new file has different data.
  const int fresh = make_sized_memfd(page);
  ASSERT_GE(fresh, 0);
  ASSERT_EQ(pwrite(fresh, "c", 1, 0), 1);
  std::thread exhausted([&] {
    rocjitsu::test::set_syscall_error(SYS_fcntl, EMFILE, F_DUPFD_CLOEXEC);
    rocjitsu::test::set_syscall_error(SYS_statx, EIO);
    ASSERT_EQ(mmap(addr, page, PROT_READ, MAP_SHARED | MAP_FIXED, fresh, 0), MAP_FAILED);
    EXPECT_EQ(errno, EIO);
  });
  exhausted.join();
  EXPECT_EQ(*static_cast<char *>(mapped), 'b');
  EXPECT_EQ(close(fresh), 0);
  EXPECT_EQ(munmap(addr, page), 0);
  EXPECT_EQ(close(file), 0);
  EXPECT_EQ(close(other), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, HugeRemapsPreserveDoorbellViews) {
  constexpr size_t huge = 2 * 1024 * 1024;
  const size_t page = static_cast<size_t>(getpagesize());
  const int fd = memfd_create("huge", MFD_HUGETLB | MFD_HUGE_2MB | MFD_CLOEXEC);
  if (fd < 0) {
    GTEST_SKIP() << "2 MiB hugetlb memfd unavailable";
  }
  ASSERT_EQ(ftruncate(fd, huge), 0);
  constexpr int rw = PROT_READ | PROT_WRITE;
  // MAP_NORESERVE needs no pool of physical huge pages. Never touch src.
  void *src = mmap(nullptr, huge, rw, MAP_SHARED | MAP_NORESERVE, fd, 0);
  if (src == MAP_FAILED) {
    close(fd);
    GTEST_SKIP() << "hugetlb mapping unavailable";
  }
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));
  void *reservation = mmap(nullptr, 2 * huge, rw, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(reservation, MAP_FAILED);
  auto *dst = reinterpret_cast<std::byte *>((reinterpret_cast<uintptr_t>(reservation) + huge - 1) &
                                            ~(huge - 1));
  auto *view = dst + page;
  const auto offset = static_cast<off_t>((uint64_t{3} << 62) | (uint64_t{gpu_id} << 46));
  ASSERT_EQ(mmap(view, page, rw, MAP_SHARED | MAP_FIXED, kfd, offset), view);
  ASSERT_EQ(mremap(src, page, page, MREMAP_FIXED | MREMAP_MAYMOVE, dst), MAP_FAILED);
  EXPECT_EQ(errno, EPERM);

  // Explicit redirection cannot displace the internal maps reader.
  using Hook = void (*)(void (*)(int, void *), void *);
  const auto hook = reinterpret_cast<Hook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  ASSERT_NE(hook, nullptr);
  struct Probe {
    int kfd, reader;
  } probe{kfd, -1};
  hook(
      [](int reader, void *arg) {
        auto &probe = *static_cast<Probe *>(arg);
        EXPECT_EQ(dup2(probe.kfd, reader), -1);
        EXPECT_EQ(errno, EBUSY);
        probe.reader = reader;
      },
      &probe);
  ASSERT_EQ(mremap(src, page, page, MREMAP_FIXED | MREMAP_MAYMOVE, dst), MAP_FAILED);
  EXPECT_EQ(errno, EPERM);
  ASSERT_GE(probe.reader, 3);
  ASSERT_EQ(dup2(kfd, probe.reader), probe.reader);

  // Exercise the smaps parser even on a kernel with PROCMAP_QUERY.
  std::thread fallback([&] {
    rocjitsu::test::set_syscall_error(SYS_ioctl, ENOTTY);
    ASSERT_EQ(mremap(src, page, page, MREMAP_FIXED | MREMAP_MAYMOVE, dst), MAP_FAILED);
    EXPECT_EQ(errno, EPERM);
  });
  fallback.join();
  EXPECT_TRUE(kfd_version_ok(probe.reader));
  EXPECT_EQ(close(probe.reader), 0);

  const int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  drm_prime_handle prime{};
  prime.fd = fd;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_PRIME_FD_TO_HANDLE, &prime), 0);
  drm_amdgpu_gem_mmap mapping{};
  mapping.in.handle = prime.handle;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_MMAP, &mapping), 0);
  ASSERT_EQ(mmap(dst, page, rw, MAP_SHARED | MAP_FIXED | MAP_NORESERVE, drm, mapping.out.addr_ptr),
            MAP_FAILED);
  EXPECT_EQ(errno, EPERM);
  drm_prime_handle exported{};
  exported.handle = prime.handle;
  exported.flags = DRM_CLOEXEC | DRM_RDWR;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_PRIME_HANDLE_TO_FD, &exported), 0);
  drm_prime_handle imported{};
  imported.fd = exported.fd;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_PRIME_FD_TO_HANDLE, &imported), 0);
  mapping.in.handle = imported.handle;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_MMAP, &mapping), 0);
  const auto reject = [&](int backing, int flags, off_t off) {
    ASSERT_EQ(mmap(dst, page, rw, flags | MAP_FIXED, backing, off), MAP_FAILED);
    EXPECT_EQ(errno, EPERM);
    unsigned char resident = 0;
    EXPECT_EQ(mincore(view, page, &resident), 0);
  };
  reject(drm, MAP_SHARED, mapping.out.addr_ptr);
  reject(exported.fd, MAP_SHARED, 0);
  reject(fd, MAP_SHARED | MAP_NORESERVE, 0);
  reject(-1, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_NORESERVE | (21 << MAP_HUGE_SHIFT), 0);
  EXPECT_EQ(gem_close(drm, imported.handle), 0);
  EXPECT_EQ(close(exported.fd), 0);
  EXPECT_EQ(gem_close(drm, prime.handle), 0);
  EXPECT_EQ(close(drm), 0);

  // A base-page segment at the same aligned address must still work.
  const int small = shmget(IPC_PRIVATE, page, 0600);
  ASSERT_GE(small, 0);
  void *mapped = shmat(small, dst, SHM_REMAP);
  EXPECT_EQ(shmctl(small, IPC_RMID, nullptr), 0);
  ASSERT_EQ(mapped, dst);
  EXPECT_EQ(shmdt(mapped), 0);
  EXPECT_EQ(munmap(view, page), 0);
  EXPECT_EQ(munmap(reservation, 2 * huge), 0);
  EXPECT_EQ(munmap(src, huge), 0);
  EXPECT_EQ(close(fd), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, HugeSystemVRemapPreservesDoorbellView) {
  constexpr size_t huge = 2 * 1024 * 1024;
  const size_t page = static_cast<size_t>(getpagesize());
  constexpr int rw = PROT_READ | PROT_WRITE;
  const int big =
      shmget(IPC_PRIVATE, page, SHM_HUGETLB | SHM_NORESERVE | 0600 | (21 << MAP_HUGE_SHIFT));
  if (big < 0) {
    GTEST_SKIP() << "2 MiB System V segment unavailable: " << strerror(errno);
  }
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));
  void *reservation = mmap(nullptr, 2 * huge, rw, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(reservation, MAP_FAILED);
  auto *dst = reinterpret_cast<std::byte *>((reinterpret_cast<uintptr_t>(reservation) + huge - 1) &
                                            ~(huge - 1));
  auto *view = dst + page;
  const auto offset = static_cast<off_t>((uint64_t{3} << 62) | (uint64_t{gpu_id} << 46));
  ASSERT_EQ(mmap(view, page, rw, MAP_SHARED | MAP_FIXED, kfd, offset), view);
  void *mapped = shmat(big, dst, SHM_REMAP);
  const int error = errno;
  EXPECT_EQ(shmctl(big, IPC_RMID, nullptr), 0);
  ASSERT_EQ(mapped, MAP_FAILED);
  EXPECT_EQ(error, EPERM);
  unsigned char resident = 0;
  EXPECT_EQ(mincore(view, page, &resident), 0);
  EXPECT_EQ(munmap(view, page), 0);
  EXPECT_EQ(munmap(reservation, 2 * huge), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, ShortHugeReplacementClearsSvmTail) {
  constexpr size_t huge = 2 * 1024 * 1024;
  const size_t page = static_cast<size_t>(getpagesize());
  constexpr int rw = PROT_READ | PROT_WRITE;
  const int backing = memfd_create("huge", MFD_CLOEXEC | MFD_HUGETLB | MFD_HUGE_2MB);
  if (backing < 0) {
    GTEST_SKIP() << "2 MiB hugetlb memfd unavailable: " << strerror(errno);
  }
  ASSERT_EQ(ftruncate(backing, huge), 0);
  void *probe = mmap(nullptr, huge, rw, MAP_SHARED | MAP_NORESERVE, backing, 0);
  if (probe == MAP_FAILED) {
    const int error = errno;
    close(backing);
    GTEST_SKIP() << "hugetlb mapping unavailable: " << strerror(error);
  }
  ASSERT_EQ(munmap(probe, huge), 0);
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));
  void *reservation = mmap(nullptr, 2 * huge + page, rw, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(reservation, MAP_FAILED);
  auto *dst = reinterpret_cast<std::byte *>((reinterpret_cast<uintptr_t>(reservation) + huge - 1) &
                                            ~(huge - 1));
  // Deny the last base page and its neighbor. Only the first belongs to
  // the rounded replacement. MAP_NORESERVE works without physical pages.
  auto *base = dst + huge - page;
  alignas(kfd_ioctl_svm_args)
      std::array<std::byte, sizeof(kfd_ioctl_svm_args) + sizeof(kfd_ioctl_svm_attribute)>
          buffer{};
  auto *svm = reinterpret_cast<kfd_ioctl_svm_args *>(buffer.data());
  const unsigned long request =
      (AMDKFD_IOC_SVM & ~(_IOC_SIZEMASK << _IOC_SIZESHIFT)) | (buffer.size() << _IOC_SIZESHIFT);
  svm->start_addr = reinterpret_cast<uintptr_t>(base);
  svm->size = 2 * page;
  svm->op = KFD_IOCTL_SVM_OP_SET_ATTR;
  svm->nattr = 1;
  svm->attrs[0] = {KFD_IOCTL_SVM_ATTR_NO_ACCESS, gpu_id};
  ASSERT_EQ(ioctl(kfd, request, svm), 0);
  const auto expect_access = [&](std::byte *address, uint32_t expected) {
    svm->start_addr = reinterpret_cast<uintptr_t>(address);
    svm->size = page;
    svm->op = KFD_IOCTL_SVM_OP_GET_ATTR;
    svm->attrs[0] = {KFD_IOCTL_SVM_ATTR_ACCESS, gpu_id};
    ASSERT_EQ(ioctl(kfd, request, svm), 0);
    EXPECT_EQ(svm->attrs[0].type, expected);
  };
  expect_access(base, KFD_IOCTL_SVM_ATTR_NO_ACCESS);
  ASSERT_EQ(mmap(dst, page, rw, MAP_SHARED | MAP_FIXED | MAP_NORESERVE, backing, 0), dst);
  expect_access(base, KFD_IOCTL_SVM_ATTR_ACCESS);
  expect_access(base + page, KFD_IOCTL_SVM_ATTR_NO_ACCESS);
  EXPECT_EQ(munmap(reservation, 2 * huge + page), 0);
  EXPECT_EQ(close(backing), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, ClientHostChangesClearOnlyReplacedSvmPolicy) {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));
  const long page_size = sysconf(_SC_PAGESIZE);
  ASSERT_GT(page_size, 0);
  const auto page = static_cast<size_t>(page_size);
  alignas(kfd_ioctl_svm_args)
      std::array<std::byte, sizeof(kfd_ioctl_svm_args) + sizeof(kfd_ioctl_svm_attribute)>
          buffer{};
  auto *svm = reinterpret_cast<kfd_ioctl_svm_args *>(buffer.data());
  const unsigned long request =
      (AMDKFD_IOC_SVM & ~(_IOC_SIZEMASK << _IOC_SIZESHIFT)) | (buffer.size() << _IOC_SIZESHIFT);
  svm->nattr = 1;
  const auto deny_access = [&](std::byte *address, size_t size) {
    svm->start_addr = reinterpret_cast<uintptr_t>(address);
    svm->size = size;
    svm->op = KFD_IOCTL_SVM_OP_SET_ATTR;
    svm->attrs[0] = {KFD_IOCTL_SVM_ATTR_NO_ACCESS, gpu_id};
    return ioctl(kfd, request, svm);
  };
  const auto expect_access = [&](std::byte *address, uint32_t expected) {
    svm->start_addr = reinterpret_cast<uintptr_t>(address);
    svm->size = page;
    svm->op = KFD_IOCTL_SVM_OP_GET_ATTR;
    svm->attrs[0] = {KFD_IOCTL_SVM_ATTR_ACCESS, gpu_id};
    ASSERT_EQ(ioctl(kfd, request, svm), 0);
    EXPECT_EQ(svm->attrs[0].type, expected);
  };

  // Another thread can claim the middle page between munmap and mremap.
  // On ENOMEM, release only the pages we still own and try a fresh range.
  std::byte *base = nullptr;
  for (int attempt = 0; attempt < 8; ++attempt) {
    auto *range = static_cast<std::byte *>(
        mmap(nullptr, 3 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    ASSERT_NE(range, MAP_FAILED);
    ASSERT_EQ(deny_access(range, 3 * page), 0);
    expect_access(range, KFD_IOCTL_SVM_ATTR_NO_ACCESS);
    ASSERT_EQ(munmap(range + page, page), 0);
    void *grown = mremap(range, page, 2 * page, 0);
    if (grown == MAP_FAILED && errno == ENOMEM) {
      ASSERT_EQ(munmap(range, page), 0);
      ASSERT_EQ(munmap(range + 2 * page, page), 0);
      continue;
    }
    ASSERT_EQ(grown, range) << strerror(errno);
    base = range;
    break;
  }
  ASSERT_NE(base, nullptr) << "mremap repeatedly returned ENOMEM during in-place expansion";
  expect_access(base, KFD_IOCTL_SVM_ATTR_NO_ACCESS);
  expect_access(base + page, KFD_IOCTL_SVM_ATTR_ACCESS);
  ASSERT_EQ(deny_access(base + page, page), 0);
  ASSERT_EQ(munmap(base, 1), 0);
  // Query the policy by address without reclaiming the freed page.
  expect_access(base, KFD_IOCTL_SVM_ATTR_ACCESS);
  expect_access(base + page, KFD_IOCTL_SVM_ATTR_NO_ACCESS);
  const int id = shmget(IPC_PRIVATE, 1, 0600);
  ASSERT_GE(id, 0);
  void *keep = shmat(id, nullptr, 0);
  ASSERT_EQ(shmctl(id, IPC_RMID, nullptr), 0);
  ASSERT_NE(keep, MAP_FAILED);
  auto *target = base + page;
  ASSERT_EQ(shmat(id, target + 1, SHM_REMAP), MAP_FAILED);
  EXPECT_EQ(errno, EINVAL);
  expect_access(target, KFD_IOCTL_SVM_ATTR_NO_ACCESS);
  ASSERT_EQ(shmat(id, target + 1, SHM_REMAP | SHM_RND), target);
  expect_access(target, KFD_IOCTL_SVM_ATTR_ACCESS);
  expect_access(base + 2 * page, KFD_IOCTL_SVM_ATTR_NO_ACCESS);
  EXPECT_EQ(shmdt(target), 0);
  EXPECT_EQ(shmdt(keep), 0);
  EXPECT_EQ(munmap(base + 2 * page, page), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, LiveSvmDenialEndsOnHostVmaReplacement) {
  using GpuAccess = int (*)(uint32_t, uint64_t, size_t);
  auto gpu_access =
      reinterpret_cast<GpuAccess>(dlsym(RTLD_DEFAULT, "rj_interposer_test_gpu_access"));
  ASSERT_NE(gpu_access, nullptr);
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));

  constexpr size_t kPage = 4096;
  void *pages =
      mmap(nullptr, 2 * kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(pages, MAP_FAILED);
  auto *second = static_cast<std::byte *>(pages) + kPage;
  alignas(kfd_ioctl_svm_args)
      std::array<std::byte, sizeof(kfd_ioctl_svm_args) + sizeof(kfd_ioctl_svm_attribute)>
          buffer{};
  auto *svm = reinterpret_cast<kfd_ioctl_svm_args *>(buffer.data());
  auto *attr = reinterpret_cast<kfd_ioctl_svm_attribute *>(svm + 1);
  svm->start_addr = reinterpret_cast<uint64_t>(pages);
  svm->size = kPage;
  svm->op = KFD_IOCTL_SVM_OP_SET_ATTR;
  svm->nattr = 1;
  attr->type = KFD_IOCTL_SVM_ATTR_NO_ACCESS;
  attr->value = gpu_id;
  const unsigned long request =
      (AMDKFD_IOC_SVM & ~(_IOC_SIZEMASK << _IOC_SIZESHIFT)) | (buffer.size() << _IOC_SIZESHIFT);
  ASSERT_EQ(ioctl(kfd, request, svm), 0);
  EXPECT_EQ(gpu_access(gpu_id, svm->start_addr, 1), 0);

  ASSERT_EQ(munmap(pages, kPage), 0);
  EXPECT_EQ(gpu_access(gpu_id, svm->start_addr, 1), 1);

  // Another thread can claim the unmapped page. Replace the page we still own.
  svm->start_addr = reinterpret_cast<uint64_t>(second);
  ASSERT_EQ(ioctl(kfd, request, svm), 0);
  EXPECT_EQ(gpu_access(gpu_id, svm->start_addr, 1), 0);

  ASSERT_EQ(
      mmap(second, kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0),
      second);
  EXPECT_EQ(gpu_access(gpu_id, svm->start_addr, 1), 1);

  void *target = mmap(nullptr, kPage, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(target, MAP_FAILED);
  svm->start_addr = reinterpret_cast<uint64_t>(target);
  ASSERT_EQ(ioctl(kfd, request, svm), 0);
  EXPECT_EQ(gpu_access(gpu_id, svm->start_addr, 1), 0);
  svm->start_addr = reinterpret_cast<uint64_t>(second);
  ASSERT_EQ(ioctl(kfd, request, svm), 0);
  ASSERT_EQ(mremap(second, kPage, kPage, MREMAP_MAYMOVE | MREMAP_FIXED, target), target);
  EXPECT_EQ(gpu_access(gpu_id, reinterpret_cast<uint64_t>(second), 1), 1);
  EXPECT_EQ(gpu_access(gpu_id, reinterpret_cast<uint64_t>(target), 1), 1);

  void *event_page =
      mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(event_page, MAP_FAILED);
  svm->start_addr = reinterpret_cast<uint64_t>(event_page);
  ASSERT_EQ(ioctl(kfd, request, svm), 0);
  EXPECT_EQ(gpu_access(gpu_id, svm->start_addr, 1), 0);
  constexpr off_t kEventsOffset = static_cast<off_t>(uint64_t{2} << 62);
  ASSERT_EQ(
      mmap(event_page, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, kfd, kEventsOffset),
      event_page);
  EXPECT_EQ(gpu_access(gpu_id, svm->start_addr, 1), 1);
  ASSERT_EQ(ioctl(kfd, request, svm), 0);
  EXPECT_EQ(gpu_access(gpu_id, svm->start_addr, 1), 0);
  ASSERT_EQ(munmap(event_page, kPage), 0);
  EXPECT_EQ(gpu_access(gpu_id, svm->start_addr, 1), 1);

  const int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  void *gem_target =
      mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(gem_target, MAP_FAILED);
  svm->start_addr = reinterpret_cast<uint64_t>(gem_target);
  ASSERT_EQ(ioctl(kfd, request, svm), 0);
  EXPECT_EQ(gpu_access(gpu_id, svm->start_addr, 1), 0);
  drm_amdgpu_gem_create create{};
  create.in.bo_size = kPage;
  create.in.alignment = kPage;
  create.in.domains = AMDGPU_GEM_DOMAIN_GTT;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_CREATE, &create), 0);
  drm_amdgpu_gem_mmap gem_mapping{};
  gem_mapping.in.handle = create.out.handle;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_MMAP, &gem_mapping), 0);
  ASSERT_EQ(mmap(gem_target, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, drm,
                 gem_mapping.out.addr_ptr),
            gem_target);
  EXPECT_EQ(gpu_access(gpu_id, svm->start_addr, 1), 1);
  EXPECT_EQ(munmap(gem_target, kPage), 0);
  EXPECT_EQ(gem_close(drm, create.out.handle), 0);
  EXPECT_EQ(close(drm), 0);

  EXPECT_EQ(munmap(target, kPage), 0);
  EXPECT_EQ(close(kfd), 0);
}

// How the test reuses a closing stream's descriptor number after libc
// releases it and before rocjitsu retires the route.
enum class SlotReuse {
  None,
  // Reopen and close the vacant number.
  Vacant,
  // Another file takes the number first and keeps it through retirement.
  Occupied,
};

void check_final_close_reports_deferred_writeback_failure(bool use_drm, bool use_snapshot,
                                                          bool stream = false,
                                                          SlotReuse reuse = SlotReuse::None) {
  using FailNext = int (*)();
  using RequestShutdown = void (*)();
  auto fail_next = reinterpret_cast<FailNext>(
      dlsym(RTLD_DEFAULT, "rj_interposer_test_fail_next_alias_close_writeback"));
  auto request_shutdown = reinterpret_cast<RequestShutdown>(
      dlsym(RTLD_DEFAULT, "rj_interposer_test_request_local_shutdown"));
  auto has_pending =
      reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "rj_interposer_test_has_pending_vm"));
  auto alias_count =
      reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "rj_interposer_test_canonical_alias_count"));
  auto ref_count =
      reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "rj_interposer_test_local_ref_count"));
  auto hold_snapshot = reinterpret_cast<void *(*)()>(
      dlsym(RTLD_DEFAULT, "rj_interposer_test_hold_local_driver_snapshot"));
  auto release_snapshot = reinterpret_cast<void (*)(void *)>(
      dlsym(RTLD_DEFAULT, "rj_interposer_test_release_local_driver_snapshot"));
  auto close_waiting = reinterpret_cast<int (*)()>(
      dlsym(RTLD_DEFAULT, "rj_interposer_test_waiting_for_local_vm_close"));
  ASSERT_NE(fail_next, nullptr);
  ASSERT_NE(request_shutdown, nullptr);
  ASSERT_NE(has_pending, nullptr);
  ASSERT_NE(alias_count, nullptr);
  ASSERT_NE(ref_count, nullptr);
  ASSERT_NE(hold_snapshot, nullptr);
  ASSERT_NE(release_snapshot, nullptr);
  ASSERT_NE(close_waiting, nullptr);

  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  const int drm = use_drm ? open_drm_render() : -1;
  if (use_drm) {
    ASSERT_GE(drm, 0);
  }
  uint32_t gpu_id = 0;
  std::ifstream gpu_id_file("/sys/class/kfd/kfd/topology/nodes/1/gpu_id");
  ASSERT_TRUE(gpu_id_file >> gpu_id);
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4096;
  allocation.gpu_id = gpu_id;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  // Export promotes an owned CPU mapping to IPC backing. Without this mmap,
  // there is no canonical alias for the deferred close to write back.
  void *mapping = mmap(nullptr, allocation.size, PROT_READ | PROT_WRITE, MAP_SHARED, kfd,
                       static_cast<off_t>(allocation.mmap_offset));
  ASSERT_NE(mapping, MAP_FAILED);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = gpu_id;
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  kfd_ioctl_map_memory_to_gpu_args grant{};
  grant.handle = allocation.handle;
  grant.n_devices = 1;
  grant.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &grant), 0) << std::strerror(errno);
  ASSERT_GT(alias_count(), 0);
  int fd = drm >= 0 ? drm : kfd;
  if (reuse != SlotReuse::None) {
    // Keep the stream slot above ordinary background opens during teardown.
    const int stream_fd = fcntl(fd, F_DUPFD_CLOEXEC, 64);
    ASSERT_GE(stream_fd, 64);
    ASSERT_EQ(close(fd), 0);
    fd = stream_fd;
  }
  const int refs_before = ref_count();
  ASSERT_GT(refs_before, 0);
  void *snapshot = use_snapshot ? hold_snapshot() : nullptr;
  if (use_snapshot) {
    ASSERT_NE(snapshot, nullptr);
  }

  ASSERT_EQ(fail_next(), 0);
  request_shutdown();
  if (drm >= 0) {
    ASSERT_EQ(close(kfd), 0);
  }
  int close_result = 0;
  int close_error = 0;
  if (use_snapshot) {
    std::thread closer([&] {
      errno = 0;
      close_result = close(drm >= 0 ? drm : kfd);
      close_error = errno;
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!close_waiting() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const bool observed_wait = close_waiting() != 0;
    release_snapshot(snapshot);
    closer.join();
    ASSERT_TRUE(observed_wait) << "final close did not wait for the in-flight snapshot";
  } else {
    if (stream) {
      auto *file = fdopen(fd, "r");
      ASSERT_NE(file, nullptr);
      struct Reuse {
        bool occupied;
        bool called = false;
        int slot = -1;
        int replacement = -1;
        int ends[2] = {-1, -1};
      } state{reuse == SlotReuse::Occupied};
      if (reuse != SlotReuse::None) {
        using Hook = void (*)(void (*)(int, void *), void *);
        auto hook = reinterpret_cast<Hook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
        ASSERT_NE(hook, nullptr);
        hook(
            +[](int slot, void *arg) {
              auto &state = *static_cast<Reuse *>(arg);
              state.called = true;
              state.slot = slot;
              if (state.occupied) {
                // Occupy the number as another thread can. The sanitizer
                // runtime makes its pipe with calls rocjitsu does not observe.
                ASSERT_EQ(syscall(SYS_pipe2, state.ends, O_CLOEXEC), 0);
                ASSERT_EQ(syscall(SYS_fcntl, state.ends[0], F_DUPFD_CLOEXEC, slot), slot);
                ASSERT_EQ(syscall(SYS_close, state.ends[0]), 0);
                state.ends[0] = slot;
              }
              // Reuse the slot detached by libc without replacing a file
              // that another thread acquired in the meantime.
              const int next = open("/dev/null", O_RDONLY | O_CLOEXEC);
              ASSERT_GE(next, 0);
              const int replacement = next == slot ? next : fcntl(next, F_DUPFD_CLOEXEC, slot);
              if (next != slot) {
                EXPECT_EQ(close(next), 0);
              }
              ASSERT_GE(replacement, 0);
              state.replacement = replacement;
              EXPECT_EQ(close(replacement), 0);
            },
            &state);
      }
      close_result = fclose(file);
      close_error = errno;
      if (reuse != SlotReuse::None) {
        EXPECT_TRUE(state.called);
      }
      if (reuse == SlotReuse::Vacant) {
        EXPECT_EQ(state.replacement, state.slot);
      }
      if (reuse == SlotReuse::Occupied) {
        EXPECT_GT(state.replacement, state.slot);
        // Neither the hook nor route retirement closed the pipe.
        struct stat occupant {};
        struct stat writer {};
        EXPECT_EQ(syscall(SYS_fstat, state.ends[0], &occupant), 0);
        EXPECT_EQ(syscall(SYS_fstat, state.ends[1], &writer), 0);
        EXPECT_EQ(occupant.st_dev, writer.st_dev);
        EXPECT_EQ(occupant.st_ino, writer.st_ino);
        EXPECT_EQ(close(state.ends[0]), 0);
        EXPECT_EQ(close(state.ends[1]), 0);
      }
    } else {
      close_result = close(fd);
      close_error = errno;
    }
  }
  EXPECT_EQ(close_result, -1);
  EXPECT_EQ(close_error, ENOMEM);
  EXPECT_EQ(has_pending(), 1);
  EXPECT_LT(ref_count(), refs_before);
  request_shutdown();
  EXPECT_EQ(has_pending(), 0);
}

TEST(InterposerDupTest, ExitingStreamCloserReleasesDetachedRoute) {
  using Hook = void (*)(void (*)(int, void *), void *);
  auto next = reinterpret_cast<Hook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  auto refs =
      reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "rj_interposer_test_local_ref_count"));
  ASSERT_NE(next, nullptr);
  ASSERT_NE(refs, nullptr);
  const int live = open_kfd();
  ASSERT_GE(live, 0);
  const int baseline = refs();
  for (bool drm : {false, true}) {
    const int fd = drm ? open_drm_render() : open_kfd();
    ASSERT_GE(fd, 0);
    FILE *file = fdopen(fd, "r");
    ASSERT_NE(file, nullptr);
    ASSERT_GT(refs(), baseline);
    auto detach = [&] {
      // Stop after libc closed the file, before rocjitsu retired its
      // route. Reusing this number before checking could hide a leak.
      next(+[](int, void *arg) { pthread_exit(arg); }, &drm);
      fclose(file);
    };
    pthread_t thread;
    auto run = +[](void *arg) -> void * {
      (*static_cast<decltype(detach) *>(arg))();
      return nullptr;
    };
    ASSERT_EQ(pthread_create(&thread, nullptr, run, &detach), 0);
    void *status = nullptr;
    ASSERT_EQ(pthread_join(thread, &status), 0);
    ASSERT_EQ(status, &drm);
    EXPECT_EQ(refs(), baseline);
  }
  EXPECT_EQ(close(live), 0);
}

TEST(InterposerDupTest, FinalKfdCloseReportsDeferredWritebackFailure) {
  check_final_close_reports_deferred_writeback_failure(false, false);
}

TEST(InterposerDupTest, FinalKfdStreamCloseReportsDeferredWritebackFailure) {
  check_final_close_reports_deferred_writeback_failure(false, false, true);
}

TEST(InterposerDupTest, ReusedKfdStreamReportsDeferredWritebackFailure) {
  check_final_close_reports_deferred_writeback_failure(false, false, true, SlotReuse::Vacant);
}

TEST(InterposerDupTest, ReusedDrmStreamReportsDeferredWritebackFailure) {
  check_final_close_reports_deferred_writeback_failure(true, false, true, SlotReuse::Vacant);
}

// The hook must leave a file that another thread placed in the slot.
TEST(InterposerDupTest, OccupiedDrmStreamSlotReportsDeferredWritebackFailure) {
  check_final_close_reports_deferred_writeback_failure(true, false, true, SlotReuse::Occupied);
}

TEST(InterposerDupTest, FinalDrmCloseReportsDeferredWritebackFailure) {
  check_final_close_reports_deferred_writeback_failure(true, false);
}

TEST(InterposerDupTest, FinalDrmStreamCloseReportsDeferredWritebackFailure) {
  check_final_close_reports_deferred_writeback_failure(true, false, true);
}

TEST(InterposerDupTest, FinalKfdCloseWaitsForSnapshotOnWritebackFailure) {
  check_final_close_reports_deferred_writeback_failure(false, true);
}

TEST(InterposerDupTest, FinalDrmCloseWaitsForSnapshotOnWritebackFailure) {
  check_final_close_reports_deferred_writeback_failure(true, true);
}

TEST(InterposerDupTest, Dup2PreservesHiddenDoorbellBacking) {
  check_hidden_backing_after_dup(HiddenBacking::Doorbell, false);
}

TEST(InterposerDupTest, Dup3PreservesHiddenDoorbellBacking) {
  check_hidden_backing_after_dup(HiddenBacking::Doorbell, true);
}

// A plain dup() of the KFD fd must keep routing KFD ioctls to the driver, and
// closing the original primary fd must not tear the process down while the dup
// still holds a reference (dup keeps the backend alive).
TEST(InterposerDupTest, DupKeepsKfdRoutingAfterPrimaryClose) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  EXPECT_TRUE(kfd_version_ok(kfd));

  int dup_fd = dup(kfd);
  ASSERT_GE(dup_fd, 0);
  EXPECT_TRUE(kfd_version_ok(dup_fd));

  // Close the primary; the dup must still route to the live KFD backend.
  EXPECT_EQ(close(kfd), 0);
  EXPECT_TRUE(kfd_version_ok(dup_fd));

  EXPECT_EQ(close(dup_fd), 0);
}

void check_dup_during_stream_close();
void check_standard_stream_races();
void check_fifo_open_with_vacancy(bool (*has_marker)() = nullptr);
void check_child_stream_close(bool socket_reuse, bool (*has_marker)(),
                              const char *path = "/dev/null");

TEST(InterposerDupTest, UnmarkedProcMapsAliasPreservesStreamFlagsAndPosition) {
  rocjitsu::test::ScopedTempDirectory dir;
  ASSERT_TRUE(dir.initialize("rj-unmarked-"));
  const auto path = dir.path() + "/maps";
  {
    std::ofstream file(path);
    file << "ordinary";
    file.close();
    ASSERT_TRUE(file.good());
  }
  for (bool cloexec : {false, true}) {
    FILE *f = fopen(("/proc/self/root" + path).c_str(), cloexec ? "re" : "r");
    ASSERT_NE(f, nullptr);
    EXPECT_EQ(fcntl(fileno(f), F_GETFD), cloexec ? FD_CLOEXEC : 0);
    EXPECT_EQ(fgetc(f), 'o');
    EXPECT_EQ(fclose(f), 0);
  }
#ifdef __GLIBC__
  for (bool marked : {false, true}) {
    std::ofstream file(path);
    file << "\xC3\xA9";
    if (marked) {
      file << "/memfd:rocjitsu_remote_kfd (deleted)";
    }
    file.close();
    ASSERT_TRUE(file.good());
    FILE *f = fopen(("/proc/self/root" + path).c_str(), "re,ccs=UTF-8");
    ASSERT_NE(f, nullptr);
    EXPECT_EQ(fcntl(fileno(f), F_GETFD), FD_CLOEXEC);
    EXPECT_GT(fwide(f, 0), 0);
    EXPECT_EQ(fgetwc(f), 0xE9u);
    if (marked) {
      for (const char c : std::string_view("/memfd:rocjitsu_remote_kfd (deleted)")) {
        EXPECT_EQ(fgetwc(f), static_cast<wint_t>(c));
      }
    }
    EXPECT_EQ(fgetwc(f), WEOF);
    EXPECT_EQ(fclose(f), 0);
  }
#endif
}

TEST(InterposerDupTest, OrdinaryMapsFifoRetainsQueuedBytes) {
  rocjitsu::test::ScopedTempDirectory dir;
  ASSERT_TRUE(dir.initialize("rj-native-maps-"));
  const auto path = dir.path() + "/maps";
  ASSERT_EQ(mkfifo(path.c_str(), 0600), 0);
  const int writer = open(path.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
  ASSERT_GE(writer, 0);
  ASSERT_EQ(write(writer, "abc", 3), 3);
  const int reader = open(("/proc/self/root" + path).c_str(), O_RDONLY | O_NONBLOCK);
  ASSERT_GE(reader, 0);
  char bytes[3]{};
  EXPECT_EQ(read(reader, bytes, sizeof(bytes)), 3);
  EXPECT_EQ(std::string_view(bytes, sizeof(bytes)), "abc");
  EXPECT_EQ(close(reader), 0);
  EXPECT_EQ(close(writer), 0);
}

// Exercise the procfs scanner with controlled byte streams. Only
// the test interposer accepts these ordinary files as input.
struct ProcInputFixture {
  ProcInputFixture() { EXPECT_EQ(setenv("ROCJITSU_TEST_PROC_INPUT", "1", 1), 0); }
  ~ProcInputFixture() { unsetenv("ROCJITSU_TEST_PROC_INPUT"); }
};

TEST(InterposerDupTest, SplitProcMapsMarkerIsRewritten) {
  ProcInputFixture fixture;
  rocjitsu::test::ScopedTempDirectory dir;
  ASSERT_TRUE(dir.initialize("rj-split-marker-"));
  const auto path = dir.path() + "/maps";
  // Leave the last byte of the longest marker for the next probe read.
  constexpr std::string_view marker = "/memfd:rocjitsu_remote_kfd (deleted)";
  const std::string prefix(8192 - marker.size() + 1, ' ');
  // No other marker may trigger a rewind if the probe loses its tail.
  {
    std::ofstream file(path);
    file << prefix << marker;
    file.close();
    ASSERT_TRUE(file.good());
  }
  std::ifstream maps("/proc/self/root" + path);
  ASSERT_TRUE(maps.good());
  const std::string contents{std::istreambuf_iterator<char>(maps), {}};
  EXPECT_EQ(contents, prefix + "/dev/kfd");
}

TEST(InterposerDupTest, ProcMapsScratchRecoversAfterGrowthFailure) {
  ProcInputFixture fixture;
  rocjitsu::test::ScopedTempDirectory dir;
  ASSERT_TRUE(dir.initialize("rj-snapshot-growth-"));
  const auto path = dir.path() + "/maps";
  const std::string unchanged =
      "/memfd:rocjitsu_alloc_renderD (deleted) /SYSV524a47ff0 (deleted) /SYSV524a47";
  {
    std::ofstream file(path);
    file << "/memfd:rocjitsu_remote_kfd (deleted)\n/memfd:rocjitsu_alloc_renderD132 (deleted)"
         << " /SYSV524a470f (deleted)\n"
         << unchanged;
    file.close();
    ASSERT_TRUE(file.good());
  }
  const auto proc = "/proc/self/root" + path;
  // A sparse tail takes the marked file past the scratch limit.
  // A retry must recover all pages after the growth failure.
  struct stat input {};
  ASSERT_EQ(stat(path.c_str(), &input), 0);
  ASSERT_EQ(truncate(path.c_str(), (128U << 20) + 1), 0);
  const int fd = open(proc.c_str(), O_RDONLY | O_CLOEXEC);
  const int error = errno;
  if (fd >= 0) {
    close(fd);
  }
  EXPECT_EQ(fd, -1);
  EXPECT_EQ(error, ENOMEM);
  ASSERT_EQ(truncate(path.c_str(), input.st_size), 0);
  std::ifstream maps(proc);
  ASSERT_TRUE(maps.good());
  const std::string contents{std::istreambuf_iterator<char>(maps), {}};
  EXPECT_EQ(contents, "/dev/kfd\n/dev/dri/renderD132 /dev/dri/renderD-shared\n" + unchanged);
}

TEST(InterposerDupTest, ProcMapsNamesRemoteKfdMarker) {
  rocjitsu::test::close_inherited_test_log();
  // The marker only exists on the remote path. RemoteDriver creates it,
  // and in local mode there is no RemoteDriver at all. $ROCJITSU_INVOCATION_DIR
  // is set for every rocjitsu-launched process regardless of backend, so gate on
  // the daemon socket actually being there instead -- otherwise this skips
  // nothing under a plain `rocjitsu --config ... --` run and fails for a reason
  // that is not a defect.
  const char *invocation_dir = getenv("ROCJITSU_INVOCATION_DIR");
  // The daemon fixture supplies its socket through the runtime directory.
  if (!invocation_dir || !*invocation_dir) {
    invocation_dir = getenv("ROCJITSU_RUNTIME_DIR");
  }
  if (invocation_dir == nullptr || *invocation_dir == '\0') {
    GTEST_SKIP() << "remote backend required";
  }
  if (access((std::string(invocation_dir) + "/daemon.sock").c_str(), F_OK) != 0) {
    GTEST_SKIP() << "remote backend required";
  }

#ifndef RJ_TEST_UBSAN_VPTR
  // With a closed standard slot, an ordinary maps read needs no
  // high file. A rewritten view may use one spare for its writer.
  const auto limited_maps = [](bool marker, bool both_low = false,
                               const char *path = "/proc/self/maps", bool one_fd = false) {
    const int saved_output = both_low ? dup(STDOUT_FILENO) : -1;
    if (both_low) {
      ASSERT_GE(saved_output, 3);
    }
    const int backup = dup(STDIN_FILENO);
    ASSERT_GE(backup, 3);
    const int spare = dup(STDIN_FILENO);
    ASSERT_GE(spare, 3);
    ASSERT_EQ(close(spare), 0);
    rlimit original{};
    ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &original), 0);
    ASSERT_EQ(close(STDIN_FILENO), 0);
    {
      RestoreLimit restore(original);
      if (both_low) {
        EXPECT_EQ(close(STDOUT_FILENO), 0);
      }
      const rlimit limit{one_fd ? 1 : static_cast<rlim_t>(spare + (marker && !both_low ? 1 : 0)),
                         original.rlim_max};
      EXPECT_EQ(setrlimit(RLIMIT_NOFILE, &limit), 0);
      rlimit fsize{};
      ASSERT_EQ(getrlimit(RLIMIT_FSIZE, &fsize), 0);
      const rlimit zero{0, fsize.rlim_max};
      EXPECT_EQ(setrlimit(RLIMIT_FSIZE, &zero), 0);
      FILE *maps = fopen(path, "re");
      EXPECT_EQ(setrlimit(RLIMIT_FSIZE, &fsize), 0);
      if (both_low) {
        EXPECT_EQ(dup2(saved_output, STDOUT_FILENO), STDOUT_FILENO);
        EXPECT_EQ(close(saved_output), 0);
      }
      EXPECT_NE(maps, nullptr) << path;
      if (maps) {
        EXPECT_EQ(fileno(maps), STDIN_FILENO);
        EXPECT_EQ(fcntl(fileno(maps), F_GETFD), FD_CLOEXEC);
        EXPECT_EQ(fcntl(fileno(maps), F_GETFL) & O_ACCMODE, O_RDONLY);
        std::string contents;
        char buf[4096];
        while (auto n = fread(buf, 1, sizeof(buf), maps)) {
          contents.append(buf, n);
        }
        EXPECT_FALSE(contents.empty());
        EXPECT_EQ(contents.find(" /dev/kfd") != std::string::npos, marker);
        EXPECT_EQ(fclose(maps), 0);
      }
    }
    EXPECT_EQ(dup2(backup, STDIN_FILENO), STDIN_FILENO);
    EXPECT_EQ(close(backup), 0);
  };
  std::string long_task = "/proc/thread-self";
  long_task.resize(PATH_MAX - sizeof("maps"), '/');
  long_task.append("maps");
  limited_maps(false);
  limited_maps(false, false, long_task.c_str(), true);
  std::string dotted = "/proc/thread-self";
  while (dotted.size() + 2 + sizeof("/maps") <= PATH_MAX) {
    dotted += "/.";
  }
  dotted += "/maps";
  limited_maps(false, false, dotted.c_str(), true);
  {
    rocjitsu::test::ScopedTempDirectory dir;
    ASSERT_TRUE(dir.initialize("rj-link-path-"));
    // The kernel can resolve this name in one walk. No lexical
    // shortening can fit both expanded task links into PATH_MAX.
    const std::string part(200, 'x');
    ASSERT_EQ(symlink(".", (dir.path() + "/" + part).c_str()), 0);
    std::string path = "/proc/thread-self/root" + dir.path();
    const std::string suffix = "/proc/thread-self/maps";
    while (path.size() + part.size() + 3 + suffix.size() < PATH_MAX) {
      path += "/" + part;
    }
    std::string root(PATH_MAX - 2 - suffix.size() - path.size(), 'y');
    ASSERT_EQ(symlink("/", (dir.path() + "/" + root).c_str()), 0);
    path += "/" + root + suffix;
    struct stat before {
    }, after{};
    ASSERT_EQ(stat(".", &before), 0);
    limited_maps(false, false, path.c_str(), true);
    ASSERT_EQ(stat(".", &after), 0);
    EXPECT_EQ(before.st_dev, after.st_dev);
    EXPECT_EQ(before.st_ino, after.st_ino);
  }
#endif
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
#ifndef RJ_TEST_UBSAN_VPTR
  limited_maps(true);
  limited_maps(true, true);
  limited_maps(true, true, "/proc/self//./maps");
  limited_maps(true, true, "/proc/thread-self/../../maps");
  limited_maps(true, true, long_task.c_str());
  limited_maps(true, true, "/proc/self/root/proc/thread-self/maps");
  {
    rocjitsu::test::ScopedTempDirectory dir;
    ASSERT_TRUE(dir.initialize("rj-link-limit-"));
    std::ofstream(dir.path() + "/maps") << "/memfd:rocjitsu_remote_kfd (deleted)";
    ASSERT_EQ(symlink(".", (dir.path() + "/again").c_str()), 0);
    std::string path = "/proc/thread-self/root" + dir.path();
    for (int n = 0; n < 39; ++n) {
      path += "/again";
    }
    path += "/maps";
    const int saved = dup(STDIN_FILENO);
    ASSERT_GE(saved, 3);
    rlimit original{};
    ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &original), 0);
    ASSERT_EQ(close(STDIN_FILENO), 0);
    {
      RestoreLimit restore(original);
      const rlimit limit{1, original.rlim_max};
      EXPECT_EQ(setrlimit(RLIMIT_NOFILE, &limit), 0);
      const int fd = open(path.c_str(), O_RDONLY);
      const auto error = errno;
      EXPECT_EQ(fd, -1);
      EXPECT_EQ(error, ELOOP);
      if (fd >= 0) {
        close(fd);
      }
    }
    EXPECT_EQ(dup2(saved, STDIN_FILENO), STDIN_FILENO);
    EXPECT_EQ(close(saved), 0);
  }
  const auto process = "/proc/" + std::to_string(getpid());
  limited_maps(true, true, (process + "/maps").c_str());
  // Resolve the caller's directory even outside the copied word.
  const int low = open("/proc/self", O_PATH | O_CLOEXEC);
  ASSERT_GE(low, 0);
  const int directory = fcntl(low, F_DUPFD_CLOEXEC, 64);
  ASSERT_GE(directory, 64);
  EXPECT_EQ(close(low), 0);
  const auto suffix = "/fd/" + std::to_string(directory) + "/maps";
  limited_maps(true, true, ("/proc/self" + suffix).c_str());
  limited_maps(true, true, (process + suffix).c_str());
  limited_maps(true, true, ("/proc/thread-self/../.." + suffix).c_str());
  limited_maps(true, true, ("/proc/thread-self" + suffix).c_str());
  limited_maps(true, true, ("/proc/thread-self/root/proc/thread-self" + suffix).c_str());
  limited_maps(true, true, ("/proc//./thread-self/../.." + suffix).c_str());
  EXPECT_EQ(close(directory), 0);
#endif

  auto has_marker = [] {
    std::ifstream maps("/proc/self/maps");
    EXPECT_TRUE(maps.is_open());
    std::string contents((std::istreambuf_iterator<char>(maps)), std::istreambuf_iterator<char>());
    EXPECT_EQ(contents.find("rocjitsu_remote_kfd"), std::string::npos);
    const auto marker = contents.find("/dev/kfd");
    if (marker == std::string::npos) {
      return false;
    }
    const size_t begin = contents.rfind('\n', marker) + 1;
    std::istringstream row(contents.substr(begin, marker - begin));
    std::string range, protection;
    uint64_t offset = UINT64_MAX;
    row >> range >> protection >> std::hex >> offset;
    EXPECT_EQ(offset, 0u);
    return true;
  };
  EXPECT_TRUE(has_marker());
  check_vram_flush(kfd, false);

  // The marker belongs to one connection. Keep it until the last reference
  // is displaced, then check that a new connection has its own lifetime.
  const int keeper = dup(kfd);
  ASSERT_GE(keeper, 0);
  const int ordinary = open("/dev/null", O_RDONLY | O_CLOEXEC);
  ASSERT_GE(ordinary, 0);
  ASSERT_EQ(dup2(ordinary, kfd), kfd);
  EXPECT_TRUE(has_marker());
  ASSERT_EQ(dup3(ordinary, keeper, O_CLOEXEC), keeper);
  EXPECT_FALSE(has_marker());
  const int reopened = open_kfd();
  ASSERT_GE(reopened, 0);
  EXPECT_TRUE(has_marker());
  auto *stream = fdopen(reopened, "r");
  ASSERT_NE(stream, nullptr);
  EXPECT_EQ(fclose(stream), 0);
  EXPECT_FALSE(has_marker());
  const int input = fcntl(STDIN_FILENO, F_DUPFD_CLOEXEC, 3);
  ASSERT_GE(input, 0);
  ASSERT_EQ(close(STDIN_FILENO), 0);
  const int client = open_kfd();
  ASSERT_GE(client, 0);
  ASSERT_TRUE(kfd_version_ok(client));
  // Private transport must leave the standard slot available.
  EXPECT_EQ(fcntl(STDIN_FILENO, F_GETFD), -1);
  EXPECT_EQ(errno, EBADF);
  EXPECT_EQ(close(client), 0);
  EXPECT_EQ(dup2(input, STDIN_FILENO), STDIN_FILENO);
  EXPECT_EQ(close(input), 0);
  EXPECT_FALSE(has_marker());
  check_fifo_open_with_vacancy(has_marker);
  check_standard_stream_races();
  check_dup_during_stream_close();
  EXPECT_FALSE(has_marker());

  for (bool socket_reuse : {false, true}) {
    check_child_stream_close(socket_reuse, has_marker);
  }
  // pclose detached the file but still waits for the child. An
  // unmarked alias must claim the reused slot and retire stale KFD.
  rocjitsu::test::ScopedTempDirectory aliases;
  ASSERT_TRUE(aliases.initialize("rj-pclose-alias-"));
  const auto path = aliases.path() + "/maps";
  {
    std::ofstream unmarked(path);
    unmarked << "regular";
    unmarked.close();
    ASSERT_TRUE(unmarked.good());
  }
  check_child_stream_close(false, has_marker, ("/proc/self/root" + path).c_str());
  EXPECT_EQ(close(ordinary), 0);
  EXPECT_EQ(close(keeper), 0);
  EXPECT_EQ(close(kfd), 0);
}

// Trap the application syscall before it changes the preview. Force
// exit without passing a failure result back through the interposer.
enum class InterruptedView { Shrink, Unmap, Replace, Clone };
static void interrupt_preview(char *preview, size_t page, InterruptedView op) {
  struct sigaction action {
  }, previous{};
  action.sa_handler = +[](int) { pthread_exit(nullptr); };
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSYS, &action, &previous), 0);
  std::jthread([&] {
    const unsigned number = op == InterruptedView::Unmap     ? SYS_munmap
                            : op == InterruptedView::Replace ? SYS_mmap
                                                             : SYS_mremap;
    auto *addr = number == SYS_mremap ? preview : preview + page;
    const auto low = static_cast<unsigned>(reinterpret_cast<uintptr_t>(addr));
    sock_filter trap[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, number, 0, 3),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, args[0])),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, low, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRAP),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    sock_fprog program{static_cast<unsigned short>(std::size(trap)), trap};
    ASSERT_EQ(prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), 0);
    ASSERT_EQ(prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program), 0);
    switch (op) {
    case InterruptedView::Shrink:
      (void)mremap(addr, 2 * page, page, MREMAP_MAYMOVE);
      break;
    case InterruptedView::Unmap:
      (void)munmap(addr, page);
      break;
    case InterruptedView::Replace:
      (void)mmap(addr, page, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      break;
    case InterruptedView::Clone:
      (void)mremap(addr, 0, page, MREMAP_MAYMOVE);
      break;
    }
    FAIL() << "Trapped operation returned";
  }).join();
  EXPECT_EQ(sigaction(SIGSYS, &previous, nullptr), 0);
}

static void map_prime_for_retirement(int target, uint64_t address = 0x2000000000ULL) {
  const int backing = make_sized_memfd(8192);
  ASSERT_GE(backing, 0);
  drm_prime_handle prime{};
  prime.fd = backing;
  ASSERT_EQ(ioctl(target, DRM_IOCTL_PRIME_FD_TO_HANDLE, &prime), 0);
  drm_amdgpu_gem_va map{};
  map.handle = prime.handle;
  map.operation = AMDGPU_VA_OP_MAP;
  map.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  map.va_address = address;
  map.map_size = 8192;
  ASSERT_EQ(ioctl(target, DRM_AMDGPU_GEM_VA_request(), &map), 0);
  EXPECT_EQ(close(backing), 0);
}

TEST(InterposerDupTest, RemoteRenderGrowthPreservesBacking) {
  rocjitsu::test::close_inherited_test_log();
  const int kfd = open_kfd(), drm = open_drm_render();
  ASSERT_GE(kfd, 0);
  ASSERT_GE(drm, 0);
  uint32_t gpu = 0;
  ASSERT_TRUE(read_gpu_id(gpu));
  constexpr int rw = PROT_READ | PROT_WRITE;
  constexpr int anon = MAP_PRIVATE | MAP_ANONYMOUS;
  const size_t page = static_cast<size_t>(getpagesize());
#ifndef RJ_TEST_UBSAN_VPTR
  // Let the first allocation consume the only spare descriptor.
  // After capacity returns, a partial render view and export must
  // prepare the client to recognize its own pages at the limit.
  {
    auto *host = static_cast<char *>(mmap(nullptr, 2 * page, rw, anon, -1, 0));
    ASSERT_NE(host, MAP_FAILED);
    kfd_ioctl_alloc_memory_of_gpu_args alloc{};
    alloc.va_addr = reinterpret_cast<uint64_t>(host);
    alloc.size = 2 * page;
    alloc.gpu_id = gpu;
    alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    rlimit saved{};
    ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &saved), 0);
    auto other = alloc;
    other.va_addr = 0;
    other.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &other), 0);
    const int spare = open("/dev/null", O_RDONLY | O_CLOEXEC);
    ASSERT_GE(spare, 3);
    ASSERT_EQ(close(spare), 0);
    {
      RestoreLimit restore{saved};
      const rlimit one{static_cast<rlim_t>(spare) + 1, saved.rlim_max};
      ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &one), 0);
      auto first = alloc;
      ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &first), 0);
      kfd_ioctl_free_memory_of_gpu_args done{};
      done.handle = first.handle;
      ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &done), 0);
      ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    }
    ASSERT_EQ(mmap(host, page, rw, MAP_FIXED | MAP_SHARED, drm, alloc.mmap_offset), host);
    kfd_ioctl_export_dmabuf_args shared{};
    shared.handle = alloc.handle;
    shared.flags = O_RDWR;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &shared), 0);
    const int input = dup(STDIN_FILENO);
    ASSERT_GE(input, 3);
    ASSERT_EQ(close(STDIN_FILENO), 0);
    {
      RestoreLimit restore{saved};
      const rlimit low{3, saved.rlim_max};
      EXPECT_EQ(setrlimit(RLIMIT_NOFILE, &low), 0);
      auto low_export = shared;
      const int rc = ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &low_export);
      EXPECT_EQ(rc, 0);
      if (!rc) {
        EXPECT_EQ(low_export.dmabuf_fd, 0u);
        EXPECT_EQ(mmap(host, 2 * page, rw, MAP_FIXED | MAP_SHARED, low_export.dmabuf_fd, 0), host);
        EXPECT_EQ(close(low_export.dmabuf_fd), 0);
      }
      EXPECT_EQ(mmap(host, 2 * page, rw, MAP_FIXED | MAP_SHARED, shared.dmabuf_fd, 0), host);
      EXPECT_EQ(fcntl(STDIN_FILENO, F_GETFD), -1);
      EXPECT_EQ(errno, EBADF);
    }
    EXPECT_EQ(dup2(input, STDIN_FILENO), STDIN_FILENO);
    EXPECT_EQ(close(input), 0);
    ASSERT_EQ(mmap(host, 2 * page, rw, MAP_FIXED | MAP_SHARED, shared.dmabuf_fd, 0), host);
    EXPECT_EQ(close(shared.dmabuf_fd), 0);
    host[page] = 'X';
    {
      RestoreLimit restore{saved};
      const rlimit full{3, saved.rlim_max};
      ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &full), 0);
      EXPECT_EQ(mmap(host, 2 * page, rw, MAP_FIXED | MAP_SHARED, drm, alloc.mmap_offset), host);
    }
    EXPECT_EQ(host[page], 'X');
    ASSERT_EQ(munmap(host, 2 * page), 0);
    kfd_ioctl_free_memory_of_gpu_args freed{};
    freed.handle = alloc.handle;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
    freed.handle = other.handle;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);

    // A 10 MiB hole can host a default pthread stack. Neither a
    // live mapping worker nor a cached stack from reading a protected
    // page may occupy it when the fixed replacement goes through.
    for (bool direct : {true, false}) {
      constexpr size_t span = 10U << 20;
      auto *base = static_cast<char *>(mmap(nullptr, span, rw, anon, -1, 0));
      ASSERT_NE(base, MAP_FAILED);
      auto sparse = alloc;
      sparse.va_addr = reinterpret_cast<uint64_t>(base);
      sparse.size = span;
      ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &sparse), 0);
      ASSERT_EQ(mmap(base, page, rw, MAP_SHARED | MAP_FIXED, drm, sparse.mmap_offset), base);
      base[0] = 'a';
      kfd_ioctl_export_dmabuf_args file{};
      file.handle = sparse.handle;
      file.flags = O_RDWR;
      if (direct) {
        ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &file), 0);
      } else {
        base[span - page] = 'b';
        ASSERT_EQ(mprotect(base + span - page, page, PROT_NONE), 0);
      }
      const int orphan = open_drm_render();
      ASSERT_GE(orphan, 0);
      map_prime_for_retirement(orphan);
      ASSERT_EQ(munmap(base + page, span - 2 * page), 0);
      ASSERT_EQ(close(orphan), 0);
      // A worker created to reap the orphan could occupy the hole.
      // Check it before MAP_FIXED can overwrite any thread stack.
      void *probe =
          mmap(base + page, span - 2 * page, PROT_NONE, anon | MAP_FIXED_NOREPLACE, -1, 0);
      ASSERT_EQ(probe, base + page);
      ASSERT_EQ(munmap(probe, span - 2 * page), 0);
      {
        RestoreLimit restore{saved};
        const rlimit full{3, saved.rlim_max};
        EXPECT_EQ(setrlimit(RLIMIT_NOFILE, &full), 0);
        const auto fd = direct ? static_cast<int>(file.dmabuf_fd) : drm;
        ASSERT_EQ(mmap(base, span, rw, MAP_FIXED | MAP_SHARED, fd, direct ? 0 : sparse.mmap_offset),
                  base);
      }
      std::thread([&] { EXPECT_EQ(base[0], 'a'); }).join();
      if (direct) {
        EXPECT_EQ(close(file.dmabuf_fd), 0);
      } else {
        EXPECT_EQ(base[span - page], 'b');
      }
      EXPECT_EQ(munmap(base, span), 0);
      freed.handle = sparse.handle;
      EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
    }

    // With two spare slots the live backings have priority over
    // procfs lookups. Free them without raising the limit.
    host = static_cast<char *>(mmap(nullptr, 2 * page, rw, anon, -1, 0));
    ASSERT_NE(host, MAP_FAILED);
    {
      RestoreLimit restore{saved};
      const int first = dup(kfd), second = dup(kfd);
      ASSERT_GE(first, 3);
      ASSERT_GT(second, first);
      ASSERT_EQ(close(first), 0);
      ASSERT_EQ(close(second), 0);
      const rlimit two{static_cast<rlim_t>(second) + 1, saved.rlim_max};
      ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &two), 0);
      uint64_t handles[2]{};
      for (size_t i = 0; i < 2; ++i) {
        auto each = alloc;
        each.handle = each.mmap_offset = 0;
        each.va_addr = reinterpret_cast<uint64_t>(host + page * i);
        each.size = page;
        ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &each), 0);
        handles[i] = each.handle;
      }
      for (auto h : handles) {
        freed.handle = h;
        EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
      }
    }
    ASSERT_EQ(munmap(host, 2 * page), 0);
    host = static_cast<char *>(mmap(nullptr, page, rw, anon, -1, 0));
    ASSERT_NE(host, MAP_FAILED);
    alloc.handle = alloc.mmap_offset = 0;
    alloc.va_addr = reinterpret_cast<uint64_t>(host);
    alloc.size = page;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    *host = 'P';
    ASSERT_EQ(mprotect(host, page, PROT_NONE), 0);
    {
      RestoreLimit restore{saved};
      const rlimit full{3, saved.rlim_max};
      ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &full), 0);
      ASSERT_EQ(mmap(host, page, rw, MAP_FIXED | MAP_SHARED, drm, alloc.mmap_offset), host);
    }
    EXPECT_EQ(*host, 'P');
    ASSERT_EQ(munmap(host, page), 0);
    freed.handle = alloc.handle;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  }
#endif
  // A retired application descriptor can now be the client's private
  // copy of the next backing. Neither input ioctl may transmit it.
  {
    int retired = open("/dev/null", O_RDONLY | O_CLOEXEC);
    ASSERT_GE(retired, 3);
    ASSERT_EQ(close(retired), 0);
    kfd_ioctl_alloc_memory_of_gpu_args alloc{};
    alloc.size = 2 * page;
    alloc.gpu_id = gpu;
    alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    ASSERT_GE(fcntl(retired, F_GETFD), 0);
    kfd_ioctl_get_dmabuf_info_args info{};
    info.dmabuf_fd = retired;
    EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_GET_DMABUF_INFO, &info), -1);
    EXPECT_EQ(errno, EBADF);
    kfd_ioctl_import_dmabuf_args in{};
    in.dmabuf_fd = retired;
    in.gpu_id = gpu;
    EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_IMPORT_DMABUF, &in), -1);
    EXPECT_EQ(errno, EBADF);
    EXPECT_EQ(in.handle, 0u);

    kfd_ioctl_export_dmabuf_args out{};
    out.handle = alloc.handle;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &out), 0);
    info.dmabuf_fd = in.dmabuf_fd = out.dmabuf_fd;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_GET_DMABUF_INFO, &info), 0);
    EXPECT_EQ(info.size, 2 * page);
    EXPECT_EQ(info.dmabuf_fd, out.dmabuf_fd);
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_IMPORT_DMABUF, &in), 0);
    EXPECT_EQ(in.dmabuf_fd, out.dmabuf_fd);
    EXPECT_EQ(close(out.dmabuf_fd), 0);
    for (auto handle : {in.handle, alloc.handle}) {
      kfd_ioctl_free_memory_of_gpu_args freed{};
      freed.handle = handle;
      EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
    }
  }
  // Linux replaces whole pages. Initializing one byte of the last
  // page must preserve the rest, including during view extension.
  for (bool extend : {false, true}) {
    auto *host = static_cast<char *>(mmap(nullptr, 2 * page, rw, anon, -1, 0));
    ASSERT_NE(host, MAP_FAILED);
    kfd_ioctl_alloc_memory_of_gpu_args alloc{};
    alloc.va_addr = reinterpret_cast<uint64_t>(host);
    alloc.size = 2 * page;
    alloc.gpu_id = gpu;
    alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    auto map = [&](size_t size) {
      return mmap(host, size, rw, MAP_FIXED | MAP_SHARED, drm, alloc.mmap_offset);
    };
    if (extend) {
      ASSERT_EQ(map(page), host);
    }
    host[page] = 'A';
    host[2 * page - 1] = 'B';
    ASSERT_EQ(map(page + 1), host);
    EXPECT_EQ(host[page], 'A');
    EXPECT_EQ(host[2 * page - 1], 'B');
    ASSERT_EQ(map(2 * page), host);
    EXPECT_EQ(host[2 * page - 1], 'B');
    EXPECT_EQ(munmap(host, 2 * page), 0);
    kfd_ioctl_free_memory_of_gpu_args freed{};
    freed.handle = alloc.handle;
    EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  }
  enum Kind { Render, Fmm, Preview };
  for (auto kind : {Render, Fmm, Preview}) {
    for (bool clone : {false, true}) {
      auto *host = static_cast<char *>(mmap(nullptr, 3 * page, rw, anon, -1, 0));
      ASSERT_NE(host, MAP_FAILED);
      host[2 * page] = 'X';
      kfd_ioctl_alloc_memory_of_gpu_args alloc{};
      alloc.va_addr = reinterpret_cast<uint64_t>(host);
      alloc.size = 3 * page;
      alloc.gpu_id = gpu;
      alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
      ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
      // Grow from a nonzero backing offset. The other CPU pages
      // remain private, even if the kernel moves the first mapping.
      auto *start = host + page;
      char *preview = nullptr;
      if (kind == Preview) {
        preview = static_cast<char *>(
            mmap(nullptr, 2 * page, PROT_READ, MAP_SHARED, drm, alloc.mmap_offset));
        ASSERT_NE(preview, MAP_FAILED);
        start = preview + page;
        if (!clone) {
          for (auto op :
               {InterruptedView::Shrink, InterruptedView::Unmap, InterruptedView::Replace}) {
            SCOPED_TRACE(static_cast<int>(op));
            ASSERT_NO_FATAL_FAILURE(interrupt_preview(preview, page, op));
            ASSERT_EQ(mremap(start, page, 2 * page, MREMAP_MAYMOVE), MAP_FAILED);
            EXPECT_EQ(errno, EAGAIN);
          }
        }
      } else if (kind == Fmm) {
        ASSERT_EQ(mmap(start, page, rw, anon | MAP_FIXED, -1, 0), start);
      } else {
        ASSERT_EQ(mmap(host, 2 * page, rw, MAP_SHARED | MAP_FIXED, drm, alloc.mmap_offset), host);
      }
      // A direct preview and one reached through growth must agree.
      ASSERT_EQ(mremap(start, clone ? 0 : page, 2 * page, MREMAP_MAYMOVE), MAP_FAILED);
      EXPECT_EQ(errno, EAGAIN);
      EXPECT_EQ(host[2 * page], 'X');
      ASSERT_EQ(madvise(host + 2 * page, page, MADV_DONTNEED), 0);
      auto *alias = static_cast<char *>(mremap(start, clone ? 0 : page, 2 * page, MREMAP_MAYMOVE));
      ASSERT_NE(alias, MAP_FAILED) << strerror(errno);
      host[2 * page] = 'X';
      ASSERT_EQ(mprotect(alias, 2 * page, rw), 0);
      alias[page] = 'Y';
      ASSERT_EQ(munmap(alias, 2 * page), 0);
      if (preview) {
        ASSERT_EQ(munmap(preview, clone ? 2 * page : page), 0);
      }
      ASSERT_EQ(munmap(host, page), 0);
      EXPECT_EQ(mmap(host, 3 * page, rw, MAP_FIXED | MAP_SHARED, drm, alloc.mmap_offset),
                MAP_FAILED);
      EXPECT_EQ(errno, EAGAIN);
      EXPECT_EQ(host[2 * page], 'X');
      ASSERT_EQ(madvise(host + 2 * page, page, MADV_DONTNEED), 0);
      ASSERT_EQ(mmap(host, 3 * page, rw, MAP_FIXED | MAP_SHARED, drm, alloc.mmap_offset), host);
      EXPECT_EQ(host[2 * page], 'Y');
      EXPECT_EQ(munmap(host, 3 * page), 0);
      kfd_ioctl_free_memory_of_gpu_args freed{};
      freed.handle = alloc.handle;
      EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
    }
  }
  // Exit during a clone leaves its destination unknown. Even if
  // the reservation is empty, neither growth nor initialization
  // may proceed until this allocation has been freed.
  {
    auto *host = mmap(nullptr, 2 * page, rw, anon, -1, 0);
    ASSERT_NE(host, MAP_FAILED);
    kfd_ioctl_alloc_memory_of_gpu_args alloc{};
    alloc.va_addr = reinterpret_cast<uint64_t>(host);
    alloc.size = 2 * page;
    alloc.gpu_id = gpu;
    alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    auto *preview =
        static_cast<char *>(mmap(nullptr, page, rw, MAP_SHARED, drm, alloc.mmap_offset));
    ASSERT_NE(preview, MAP_FAILED);
    // Model an unreported destination that has no client view record.
    void *unknown = reinterpret_cast<void *>(syscall(SYS_mremap, preview, 0, page, MREMAP_MAYMOVE));
    ASSERT_NE(unknown, MAP_FAILED);
    ASSERT_NO_FATAL_FAILURE(interrupt_preview(preview, page, InterruptedView::Clone));
    ASSERT_EQ(mremap(unknown, page, 2 * page, MREMAP_MAYMOVE), MAP_FAILED);
    EXPECT_EQ(errno, EAGAIN);
    ASSERT_EQ(mmap(host, 2 * page, rw, MAP_FIXED | MAP_SHARED, drm, alloc.mmap_offset), MAP_FAILED);
    EXPECT_EQ(errno, EAGAIN);
    ASSERT_EQ(mmap(host, page, rw, MAP_FIXED | anon, -1, 0), MAP_FAILED);
    EXPECT_EQ(errno, EAGAIN);
    EXPECT_EQ(munmap(unknown, page), 0);
    EXPECT_EQ(munmap(preview, page), 0);
    EXPECT_EQ(munmap(host, 2 * page), 0);
    kfd_ioctl_free_memory_of_gpu_args freed{};
    freed.handle = alloc.handle;
    EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  }
  // A move of a full preview can replace the entire reservation.
  // On the next fixed mmap, its resident data is the GPU backing.
  for (bool grant_first : {false, true}) {
    const size_t bytes = 2 * page;
    auto *host = static_cast<char *>(mmap(nullptr, bytes, rw, anon, -1, 0));
    ASSERT_NE(host, MAP_FAILED);
    kfd_ioctl_alloc_memory_of_gpu_args alloc{};
    alloc.va_addr = reinterpret_cast<uint64_t>(host);
    alloc.size = bytes;
    alloc.gpu_id = gpu;
    alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    if (grant_first) {
      kfd_ioctl_map_memory_to_gpu_args grant{};
      grant.handle = alloc.handle;
      grant.n_devices = 1;
      grant.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu);
      ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &grant), 0);
    }
    auto *preview =
        static_cast<char *>(mmap(nullptr, bytes, rw, MAP_SHARED, drm, alloc.mmap_offset));
    ASSERT_NE(preview, MAP_FAILED);
    preview[0] = 'A';
    ASSERT_EQ(mremap(preview, bytes, bytes, MREMAP_MAYMOVE | MREMAP_FIXED, host), host);
    host[page] = 'B';
    EXPECT_EQ(mmap(host, bytes, rw, MAP_FIXED | MAP_SHARED, drm, alloc.mmap_offset), host);
    EXPECT_EQ(host[0], 'A');
    EXPECT_EQ(host[page], 'B');
    EXPECT_EQ(munmap(host, bytes), 0);
    kfd_ioctl_free_memory_of_gpu_args freed{};
    freed.handle = alloc.handle;
    EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  }
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, RemotePrimeImportRetainsExportedBacking) {
  rocjitsu::test::close_inherited_test_log();
  const char *runtime_dir = getenv("ROCJITSU_RUNTIME_DIR");
  ASSERT_NE(runtime_dir, nullptr);
  ASSERT_EQ(access((std::string(runtime_dir) + "/daemon.sock").c_str(), F_OK), 0);

  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4096;
  allocation.gpu_id = gpu_id;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                     KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);

  kfd_ioctl_export_dmabuf_args exported{};
  exported.handle = allocation.handle;
  exported.flags = O_CLOEXEC;
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &exported), 0);
  const int export_fd = static_cast<int>(exported.dmabuf_fd);
  ASSERT_GE(export_fd, 0);
  struct stat backing {};
  ASSERT_EQ(fstat(export_fd, &backing), 0);
  EXPECT_EQ(backing.st_size, 4096);

  // No new fd (including the classification pin) fits. The accepted
  // backing must still be reachable through the public KFD descriptor.
  struct stat native {};
  ASSERT_EQ(syscall(SYS_fstat, export_fd, &native), 0);
  rlimit original{};
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &original), 0);
  // A token also needs poll(nfds=1) to validate keeper liveness.
#ifndef RJ_TEST_UBSAN_VPTR
  const rlimit none{S_ISSOCK(native.st_mode) ? 3u : 0u, original.rlim_max};
  ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &none), 0);
#endif
  void *mapped =
      mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, kfd, allocation.mmap_offset);
  const int mapped_error = errno;
  void *alias = mmap(nullptr, 4096, PROT_READ, MAP_SHARED, export_fd, 0);
  const int alias_error = errno;
  ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &original), 0);
  // File tokens need a fresh reply socket to reach the underlying file.
  // Check exhaustion and retry, without allowing a native mapping to fail.
  if (S_ISSOCK(native.st_mode)) {
    if (mapped == MAP_FAILED) {
      EXPECT_EQ(mapped_error, EMFILE);
      mapped = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, kfd, allocation.mmap_offset);
    }
    if (alias == MAP_FAILED) {
      EXPECT_EQ(alias_error, EMFILE);
      alias = mmap(nullptr, 4096, PROT_READ, MAP_SHARED, export_fd, 0);
    }
  }
  ASSERT_NE(mapped, MAP_FAILED);
  ASSERT_NE(alias, MAP_FAILED);
  *static_cast<char *>(mapped) = 'M';
  EXPECT_EQ(*static_cast<char *>(alias), 'M');
  EXPECT_EQ(munmap(alias, 4096), 0);
  EXPECT_EQ(munmap(mapped, 4096), 0);

  const int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  drm_prime_handle imported{};
  imported.fd = export_fd;
  {
#ifndef RJ_TEST_UBSAN_VPTR
    // Capture the stable export even if this leaves only one slot
    // for the policy query on the keeper token.
    const int one = dup(export_fd), two = dup(export_fd);
    ASSERT_GE(one, 3);
    ASSERT_GT(two, one);
    EXPECT_EQ(close(one), 0);
    EXPECT_EQ(close(two), 0);
    RestoreLimit restore{original};
    const rlimit limit{static_cast<rlim_t>(two + 1), original.rlim_max};
    EXPECT_EQ(setrlimit(RLIMIT_NOFILE, &limit), 0);
#endif
    ASSERT_EQ(ioctl(drm, DRM_IOCTL_PRIME_FD_TO_HANDLE, &imported), 0);
  }
  ASSERT_NE(imported.handle, 0u);

  drm_amdgpu_gem_create_in info{};
  drm_amdgpu_gem_op query{};
  query.handle = imported.handle;
  query.op = AMDGPU_GEM_OP_GET_GEM_CREATE_INFO;
  query.value = reinterpret_cast<uint64_t>(&info);
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_OP, &query), 0);
  EXPECT_EQ(info.domains, static_cast<uint64_t>(AMDGPU_GEM_DOMAIN_VRAM));

  drm_prime_handle returned{};
  returned.handle = imported.handle;
  returned.flags = DRM_CLOEXEC | DRM_RDWR;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_PRIME_HANDLE_TO_FD, &returned), 0);
  struct stat returned_backing {};
  ASSERT_EQ(fstat(returned.fd, &returned_backing), 0);
  EXPECT_EQ(returned_backing.st_size, 4096);
  EXPECT_EQ(close(returned.fd), 0);
  EXPECT_EQ(gem_close(drm, imported.handle), 0);

  // A fresh exec has neither pending_gem_flags_ nor the exporting client's
  // GemObject. Keep only a descriptor alive while the source client closes.
  int gate[2];
  ASSERT_EQ(pipe2(gate, O_CLOEXEC), 0);
  const int child_export = dup(export_fd);
  const int child_gate = dup(gate[0]);
  ASSERT_GE(child_export, 0);
  ASSERT_GE(child_gate, 0);
  ASSERT_EQ(fcntl(child_export, F_SETFD, 0), 0);
  ASSERT_EQ(fcntl(child_gate, F_SETFD, 0), 0);
  std::string import_env = "RJ_TEST_REMOTE_PRIME_FD=" + std::to_string(child_export);
  std::string gate_env = "RJ_TEST_REMOTE_PRIME_GATE=" + std::to_string(child_gate);
  std::vector<char *> environment;
  for (char **entry = environ; *entry; ++entry) {
    environment.push_back(*entry);
  }
  environment.push_back(import_env.data());
  environment.push_back(gate_env.data());
  environment.push_back(nullptr);
  char executable[] = "/proc/self/exe";
  char filter[] = "--gtest_filter=InterposerDupTest.RemotePrimeSecondClientImport";
  char *arguments[] = {executable, filter, nullptr};
  pid_t child = -1;
  ASSERT_EQ(posix_spawn(&child, executable, nullptr, nullptr, arguments, environment.data()), 0);
  ASSERT_EQ(close(child_export), 0);
  ASSERT_EQ(close(child_gate), 0);
  ASSERT_EQ(close(gate[0]), 0);
  EXPECT_EQ(close(export_fd), 0);
  EXPECT_EQ(close(drm), 0);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(close(kfd), 0);
  const char released = 1;
  ASSERT_EQ(write(gate[1], &released, 1), 1);
  EXPECT_EQ(close(gate[1]), 0);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST(InterposerDupTest, RemotePrimeSecondClientImport) {
  const char *import_env = getenv("RJ_TEST_REMOTE_PRIME_FD");
  const char *gate_env = getenv("RJ_TEST_REMOTE_PRIME_GATE");
  if (!import_env || !gate_env) {
    GTEST_SKIP() << "run by RemotePrimeImportRetainsExportedBacking after exec";
  }
  const int export_fd = std::atoi(import_env);
  const int gate_fd = std::atoi(gate_env);
  ASSERT_GE(export_fd, 0);
  ASSERT_GE(gate_fd, 0);
  char released = 0;
  ASSERT_EQ(read(gate_fd, &released, 1), 1);
  ASSERT_EQ(released, 1);
  ASSERT_EQ(close(gate_fd), 0);

  const int kfd = open_kfd();
  const int drm = open_drm_render();
  ASSERT_GE(kfd, 0);
  ASSERT_GE(drm, 0);
  drm_prime_handle imported{};
  imported.fd = export_fd;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_PRIME_FD_TO_HANDLE, &imported), 0);
  ASSERT_NE(imported.handle, 0u);
  drm_amdgpu_gem_create_in info{};
  drm_amdgpu_gem_op query{};
  query.handle = imported.handle;
  query.op = AMDGPU_GEM_OP_GET_GEM_CREATE_INFO;
  query.value = reinterpret_cast<uint64_t>(&info);
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_OP, &query), 0);
  EXPECT_EQ(info.domains, static_cast<uint64_t>(AMDGPU_GEM_DOMAIN_VRAM));

  drm_amdgpu_gem_va map{};
  map.handle = imported.handle;
  map.operation = AMDGPU_VA_OP_MAP;
  map.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  map.va_address = 0x2200000000ULL;
  map.map_size = 4096;
  const auto request = DRM_AMDGPU_GEM_VA_request();
  ASSERT_EQ(ioctl(drm, request, &map), 0);
  const auto remote_mtype =
      reinterpret_cast<int (*)(uint64_t)>(dlsym(RTLD_DEFAULT, "rj_interposer_test_remote_mtype"));
  ASSERT_NE(remote_mtype, nullptr);
  EXPECT_EQ(remote_mtype(map.va_address), 0); // Mtype::UC in the daemon PTE.
  map.operation = AMDGPU_VA_OP_UNMAP;
  map.flags = 0;
  EXPECT_EQ(ioctl(drm, request, &map), 0);
  EXPECT_EQ(gem_close(drm, imported.handle), 0);
  EXPECT_EQ(close(export_fd), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, RemoteGemVaPartialClearKeepsRemainingRange) {
  const char *runtime_dir = getenv("ROCJITSU_RUNTIME_DIR");
  ASSERT_NE(runtime_dir, nullptr);
  ASSERT_EQ(access((std::string(runtime_dir) + "/daemon.sock").c_str(), F_OK), 0);
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  const int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  constexpr uint64_t kVa = 0x2000000000ULL;
  constexpr uint64_t kSize = 8192;
  const int backing = make_sized_memfd(kSize);
  ASSERT_GE(backing, 0);
  drm_prime_handle prime{};
  prime.fd = backing;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_PRIME_FD_TO_HANDLE, &prime), 0);
  ASSERT_NE(prime.handle, 0u);

  const unsigned long request = DRM_AMDGPU_GEM_VA_request();
  drm_amdgpu_gem_va map{};
  map.handle = prime.handle;
  map.operation = AMDGPU_VA_OP_MAP;
  map.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  map.va_address = kVa;
  map.map_size = kSize;
  ASSERT_EQ(ioctl(drm, request, &map), 0);

  drm_amdgpu_gem_va clear{};
  clear.operation = AMDGPU_VA_OP_CLEAR;
  clear.va_address = kVa + 4096;
  clear.map_size = 4096;
  ASSERT_EQ(ioctl(drm, request, &clear), 0);
  map.va_address = kVa + 4096;
  map.offset_in_bo = 4096;
  map.map_size = 4096;
  ASSERT_EQ(ioctl(drm, request, &map), 0);

  drm_amdgpu_gem_va unmap = map;
  unmap.operation = AMDGPU_VA_OP_UNMAP;
  unmap.flags = 0;
  ASSERT_EQ(ioctl(drm, request, &unmap), 0);
  unmap.va_address = kVa;
  unmap.offset_in_bo = 0;
  ASSERT_EQ(ioctl(drm, request, &unmap), 0);
  EXPECT_EQ(gem_close(drm, prime.handle), 0);
  EXPECT_EQ(close(backing), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, RemoteGemVaRejectedReplacePreservesOriginal) {
  const char *runtime_dir = getenv("ROCJITSU_RUNTIME_DIR");
  ASSERT_NE(runtime_dir, nullptr);
  ASSERT_EQ(access((std::string(runtime_dir) + "/daemon.sock").c_str(), F_OK), 0);
  const int kfd = open_kfd();
  const int drm = open_drm_render();
  ASSERT_GE(kfd, 0);
  ASSERT_GE(drm, 0);
  constexpr uint64_t kVa = 0x2100000000ULL;
  const int original_fd = make_sized_memfd(4096);
  ASSERT_GE(original_fd, 0);
  const int sealed_fd = memfd_create("rocjitsu-sealed-replace", MFD_CLOEXEC | MFD_ALLOW_SEALING);
  ASSERT_GE(sealed_fd, 0);
  ASSERT_EQ(ftruncate(sealed_fd, 4096), 0);
  ASSERT_EQ(fcntl(sealed_fd, F_ADD_SEALS, F_SEAL_WRITE), 0);
  drm_prime_handle original{};
  original.fd = original_fd;
  drm_prime_handle replacement{};
  replacement.fd = sealed_fd;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_PRIME_FD_TO_HANDLE, &original), 0);
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_PRIME_FD_TO_HANDLE, &replacement), 0);

  const auto request = DRM_AMDGPU_GEM_VA_request();
  drm_amdgpu_gem_va map{};
  map.handle = original.handle;
  map.operation = AMDGPU_VA_OP_MAP;
  map.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  map.va_address = kVa;
  map.map_size = 4096;
  ASSERT_EQ(ioctl(drm, request, &map), 0);

  drm_amdgpu_gem_va replace = map;
  replace.handle = replacement.handle;
  replace.operation = AMDGPU_VA_OP_REPLACE;
  EXPECT_EQ(ioctl(drm, request, &replace), -1);
  EXPECT_EQ(errno, EPERM);
  replace.operation = AMDGPU_VA_OP_UNMAP;
  replace.flags = 0;
  EXPECT_EQ(ioctl(drm, request, &replace), -1);
  EXPECT_EQ(errno, EINVAL);

  // Sparse residency is currently local to the in-process KFD backend. A
  // daemon refusal must precede any client interval or resident PTE mutation.
  for (uint32_t operation : {AMDGPU_VA_OP_MAP, AMDGPU_VA_OP_REPLACE, AMDGPU_VA_OP_UNMAP}) {
    drm_amdgpu_gem_va sparse{};
    sparse.operation = operation;
    sparse.flags = AMDGPU_VM_PAGE_PRT;
    sparse.va_address = operation == AMDGPU_VA_OP_MAP ? kVa + 4096 : kVa;
    sparse.map_size = 4096;
    EXPECT_EQ(ioctl(drm, request, &sparse), -1);
    EXPECT_EQ(errno, EOPNOTSUPP);
  }
  map.operation = AMDGPU_VA_OP_UNMAP;
  map.flags = 0;
  EXPECT_EQ(ioctl(drm, request, &map), 0)
      << "a rejected replacement must retain the original owner and PTE";

  EXPECT_EQ(gem_close(drm, replacement.handle), 0);
  EXPECT_EQ(gem_close(drm, original.handle), 0);
  EXPECT_EQ(close(sealed_fd), 0);
  EXPECT_EQ(close(original_fd), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, RemoteGemVaReplacePreservesOriginalTail) {
  const char *runtime_dir = getenv("ROCJITSU_RUNTIME_DIR");
  ASSERT_NE(runtime_dir, nullptr);
  ASSERT_EQ(access((std::string(runtime_dir) + "/daemon.sock").c_str(), F_OK), 0);
  const int kfd = open_kfd();
  const int drm = open_drm_render();
  ASSERT_GE(kfd, 0);
  ASSERT_GE(drm, 0);
  constexpr uint64_t kVa = 0x2300000000ULL;
  const int original_fd = make_sized_memfd(8192);
  const int replacement_fd = make_sized_memfd(4096);
  ASSERT_GE(original_fd, 0);
  ASSERT_GE(replacement_fd, 0);
  drm_prime_handle original{};
  original.fd = original_fd;
  drm_prime_handle replacement{};
  replacement.fd = replacement_fd;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_PRIME_FD_TO_HANDLE, &original), 0);
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_PRIME_FD_TO_HANDLE, &replacement), 0);

  const auto request = DRM_AMDGPU_GEM_VA_request();
  drm_amdgpu_gem_va map{};
  map.handle = original.handle;
  map.operation = AMDGPU_VA_OP_MAP;
  map.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  map.va_address = kVa;
  map.map_size = 8192;
  ASSERT_EQ(ioctl(drm, request, &map), 0);
  drm_amdgpu_gem_va replace = map;
  replace.handle = replacement.handle;
  replace.operation = AMDGPU_VA_OP_REPLACE;
  replace.map_size = 4096;
  ASSERT_EQ(ioctl(drm, request, &replace), 0);

  map.operation = AMDGPU_VA_OP_UNMAP;
  map.flags = 0;
  map.map_size = 4096;
  EXPECT_EQ(ioctl(drm, request, &map), -1);
  EXPECT_EQ(errno, EINVAL);
  map.va_address += 4096;
  map.offset_in_bo = 4096;
  EXPECT_EQ(ioctl(drm, request, &map), 0);
  replace.operation = AMDGPU_VA_OP_UNMAP;
  replace.flags = 0;
  EXPECT_EQ(ioctl(drm, request, &replace), 0);

  EXPECT_EQ(gem_close(drm, replacement.handle), 0);
  EXPECT_EQ(gem_close(drm, original.handle), 0);
  EXPECT_EQ(close(replacement_fd), 0);
  EXPECT_EQ(close(original_fd), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

// fcntl(F_DUPFD_CLOEXEC) is the dup path libdrm uses; it must also preserve KFD
// routing on the duplicate.
TEST(InterposerDupTest, FcntlDupfdKeepsKfdRouting) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);

  int dup_fd = fcntl(kfd, F_DUPFD_CLOEXEC, 0);
  ASSERT_GE(dup_fd, 0);
  EXPECT_TRUE(kfd_version_ok(dup_fd));

  EXPECT_EQ(close(dup_fd), 0);
  // Original still routes.
  EXPECT_TRUE(kfd_version_ok(kfd));
  EXPECT_EQ(close(kfd), 0);
}

// The memory keeper takes its lease with OFD locks, which go through the
// interposed fcntl with a pointer argument. Take a write lock on a temporary
// file, check that F_OFD_GETLK reports the conflict from a second open of the
// same file, then release the lock. This catches a dropped vararg pointer
// without starting the keeper.
TEST(InterposerDupTest, FcntlOfdLocksReachTheRealFileTable) {
  rocjitsu::test::ScopedTempFile lock_file;
  ASSERT_TRUE(lock_file.initialize("rocjitsu_ofd_lock"));

  int first = open(lock_file.path().c_str(), O_RDWR | O_CLOEXEC);
  ASSERT_GE(first, 0);
  int second = open(lock_file.path().c_str(), O_RDWR | O_CLOEXEC);
  ASSERT_GE(second, 0);

  struct flock lease {};
  lease.l_type = F_WRLCK;
  lease.l_whence = SEEK_SET;
  lease.l_start = 0;
  lease.l_len = 0;
  ASSERT_EQ(fcntl(first, F_OFD_SETLK, &lease), 0) << std::strerror(errno);

  // The lock is open-file-description scoped: a second open of the same path
  // must observe the conflict. F_OFD_GETLK reports the conflicting lock with
  // l_pid set to -1, since an OFD lock is not tied to a process id.
  struct flock conflict {};
  conflict.l_type = F_WRLCK;
  conflict.l_whence = SEEK_SET;
  conflict.l_start = 0;
  conflict.l_len = 0;
  ASSERT_EQ(fcntl(second, F_OFD_GETLK, &conflict), 0) << std::strerror(errno);
  EXPECT_EQ(conflict.l_type, F_WRLCK);
  EXPECT_EQ(conflict.l_pid, -1);

  // Unlock through the waiting variant; nothing conflicts, so it returns at
  // once and a third probe no longer reports the lock.
  struct flock release {};
  release.l_type = F_UNLCK;
  release.l_whence = SEEK_SET;
  release.l_start = 0;
  release.l_len = 0;
  ASSERT_EQ(fcntl(first, F_OFD_SETLKW, &release), 0) << std::strerror(errno);
  struct flock clear {};
  clear.l_type = F_WRLCK;
  clear.l_whence = SEEK_SET;
  clear.l_start = 0;
  clear.l_len = 0;
  ASSERT_EQ(fcntl(second, F_OFD_GETLK, &clear), 0) << std::strerror(errno);
  EXPECT_EQ(clear.l_type, F_UNLCK);

  EXPECT_EQ(close(second), 0);
  EXPECT_EQ(close(first), 0);
}

// dup2 that OVERWRITES the primary KFD fd number must invalidate the old primary
// identity: after dup2(other, kfd) the kfd number now names 'other', so KFD
// ioctls on it must NOT be routed to the (now-replaced) KFD backend, and closing
// it must behave like closing a normal fd.
TEST(InterposerDupTest, Dup2OverPrimaryInvalidatesKfdIdentity) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  EXPECT_TRUE(kfd_version_ok(kfd));

  // A plain pipe fd to overwrite the primary KFD fd number with.
  int pipefd[2];
  ASSERT_EQ(pipe(pipefd), 0);

  // Overwrite the KFD primary number with the read end of the pipe.
  ASSERT_EQ(dup2(pipefd[0], kfd), kfd);

  // The kfd number now refers to the pipe, not the KFD backend: a KFD ioctl must
  // no longer succeed against it.
  EXPECT_FALSE(kfd_version_ok(kfd));

  // The last daemon reference was displaced. A new connection must leave
  // the replacement usable, even when we later install KFD at the same slot.
  int reopened = open_kfd();
  ASSERT_GE(reopened, 0);
  ASSERT_NE(reopened, kfd);
  EXPECT_TRUE(kfd_version_ok(reopened));
  ASSERT_EQ(write(pipefd[1], "x", 1), 1);
  char value = 0;
  ASSERT_EQ(read(kfd, &value, 1), 1);
  EXPECT_EQ(value, 'x');
  ASSERT_EQ(dup2(reopened, kfd), kfd);
  EXPECT_EQ(close(reopened), 0);
  EXPECT_TRUE(kfd_version_ok(kfd));
  EXPECT_EQ(close(kfd), 0);
  EXPECT_EQ(close(pipefd[0]), 0);
  EXPECT_EQ(close(pipefd[1]), 0);
}

// dup2 of the KFD fd ONTO a fresh number must make the target route KFD ioctls,
// and the reference bookkeeping must let both fds be closed without prematurely
// destroying the backend.
TEST(InterposerDupTest, Dup2OntoFreshFdRoutesKfd) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);

  // Reserve a target fd number with a pipe end, then dup2 the KFD fd onto it.
  int pipefd[2];
  ASSERT_EQ(pipe(pipefd), 0);
  int target = pipefd[0];

  ASSERT_EQ(dup2(kfd, target), target);
  EXPECT_TRUE(kfd_version_ok(target));

  // Close the primary; the dup2 target keeps the backend alive.
  EXPECT_EQ(close(kfd), 0);
  EXPECT_TRUE(kfd_version_ok(target));

  EXPECT_EQ(close(target), 0);
  EXPECT_EQ(close(pipefd[1]), 0);
}

// dup3 of the KFD fd onto a fresh number must route KFD ioctls to the target,
// and dup3(fd, fd, flags) must fail with EINVAL without disturbing tracking (the
// interposer's reserve/reconcile path must roll back cleanly on that failure).
TEST(InterposerDupTest, Dup3RoutesKfdAndRejectsSameFd) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  EXPECT_TRUE(kfd_version_ok(kfd));

  // dup3(fd, fd, ...) is required to fail with EINVAL and leave fd untouched.
  errno = 0;
  EXPECT_EQ(dup3(kfd, kfd, O_CLOEXEC), -1);
  EXPECT_EQ(errno, EINVAL);
  // The primary must still route after the rejected dup3 (no tracking disturbed).
  EXPECT_TRUE(kfd_version_ok(kfd));

  // dup3 onto a fresh number routes KFD, and both fds close cleanly.
  int pipefd[2];
  ASSERT_EQ(pipe(pipefd), 0);
  int target = pipefd[0];
  ASSERT_EQ(dup3(kfd, target, O_CLOEXEC), target);
  EXPECT_TRUE(kfd_version_ok(target));

  EXPECT_EQ(close(kfd), 0);
  EXPECT_TRUE(kfd_version_ok(target)); // dup3 target keeps the backend alive.

  EXPECT_EQ(close(target), 0);
  EXPECT_EQ(close(pipefd[1]), 0);
}

TEST(InterposerDupTest, VforkChildCloseKeepsParentKfdRoutable) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));

  pid_t child = vfork();
  ASSERT_NE(child, -1);
  if (child == 0) {
    close(kfd);
    _exit(0);
  }

  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  ASSERT_EQ(WEXITSTATUS(status), 0);
  EXPECT_TRUE(kfd_version_ok(kfd));
  EXPECT_EQ(close(kfd), 0);
}

// A dup and a second open each own a live descriptor. Replacing the
// original must leave both routable, even across another open.
TEST(InterposerDupTest, ReopenAfterPrimaryOverwriteKeepsBackend) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  EXPECT_TRUE(kfd_version_ok(kfd));

  // A dup keeps the backend alive across the primary's overwrite.
  int keeper = dup(kfd);
  ASSERT_GE(keeper, 0);
  EXPECT_TRUE(kfd_version_ok(keeper));

  // Overwrite the primary fd number with an unrelated pipe end. After dup2 the
  // kfd number aliases the pipe read-end, so pipefd[0] is redundant and must be
  // closed to avoid leaking a descriptor across the other tests in this process.
  int pipefd[2];
  ASSERT_EQ(pipe(pipefd), 0);
  ASSERT_EQ(dup2(pipefd[0], kfd), kfd);
  EXPECT_EQ(close(pipefd[0]), 0);
  // The overwritten number now names the pipe, not the KFD backend.
  EXPECT_FALSE(kfd_version_ok(kfd));
  // The dup still routes: the backend stayed alive.
  EXPECT_TRUE(kfd_version_ok(keeper));

  int kfd2 = open_kfd();
  ASSERT_GE(kfd2, 0) << "reopen after primary overwrite returned " << kfd2;
  EXPECT_TRUE(kfd_version_ok(kfd2));
  EXPECT_TRUE(kfd_version_ok(keeper));

  int independent = open_kfd();
  ASSERT_GE(independent, 0);
  ASSERT_NE(independent, kfd2);
  ASSERT_EQ(dup3(kfd, kfd2, O_CLOEXEC), kfd2);
  EXPECT_FALSE(kfd_version_ok(kfd2));
  EXPECT_TRUE(kfd_version_ok(independent));
  EXPECT_TRUE(kfd_version_ok(keeper));

  EXPECT_EQ(close(independent), 0);
  EXPECT_EQ(close(kfd2), 0);
  EXPECT_EQ(close(keeper), 0);
  EXPECT_EQ(close(kfd), 0); // closes the pipe-read dup installed over the number
  EXPECT_EQ(close(pipefd[1]), 0);
}

// Repeated overwrite and reopen must preserve the keeper, including
// while another thread duplicates it and closes its copies.
TEST(InterposerDupTest, SerializedReopenUnderContentionStaysRoutable) {
  int primary = open_kfd();
  ASSERT_GE(primary, 0);
  ASSERT_TRUE(kfd_version_ok(primary));
  int keeper = dup(primary); // distinct number; holds the backend across reopens
  ASSERT_GE(keeper, 0);
  ASSERT_TRUE(kfd_version_ok(keeper));

  constexpr int kIters = 500;
  std::atomic<bool> stop{false};

  // Background churn: dup the keeper and close it, exercising backend
  // retain/release concurrently with the reopen loop below. A short yield/sleep
  // between iterations keeps the contention window open without spinning a full
  // core (which would add CI flakiness/timeouts under parallel test runs).
  std::thread churn([&] {
    while (!stop.load(std::memory_order_relaxed)) {
      int d = dup(keeper);
      if (d >= 0) {
        close(d);
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  });

  // Use non-fatal checks (EXPECT_*/break) rather than ASSERT_* inside the loop:
  // the churn thread is joinable here, so a fatal assertion that returned early
  // would skip stop/join and terminate the process. Any setup failure breaks to
  // the shutdown path below.
  int bad = 0;
  bool setup_failed = false;
  for (int i = 0; i < kIters; ++i) {
    // Overwrite the current primary fd number with a pipe end, releasing the
    // original reference (keeper keeps the backend alive). After
    // dup2 the primary number aliases the pipe read-end, so close both the
    // now-redundant pipefd[0] and the aliased primary number, plus pipefd[1].
    int pipefd[2];
    if (pipe(pipefd) != 0) {
      setup_failed = true;
      break;
    }
    if (dup2(pipefd[0], primary) != primary) {
      setup_failed = true;
      close(pipefd[0]);
      close(pipefd[1]);
      break;
    }
    close(primary); // now the pipe-read dup installed over the number
    close(pipefd[0]);
    close(pipefd[1]);

    // Reopen: the slot was cleared, so this must re-mint a fresh, routable
    // primary (a distinct number from the still-open keeper).
    primary = open_kfd();
    if (primary < 0) {
      ++bad;
      primary = dup(keeper); // recover so the loop can continue overwriting
      if (primary < 0) {     // recovery also failed under fd pressure: stop.
        setup_failed = true;
        break;
      }
      continue;
    }
    if (!kfd_version_ok(primary)) {
      ++bad;
    }
  }

  stop.store(true);
  churn.join();

  EXPECT_TRUE(kfd_version_ok(keeper));
  EXPECT_FALSE(setup_failed) << "pipe()/dup2() failed under resource pressure";
  EXPECT_EQ(bad, 0) << "a reopen returned -1 or a non-routable fd under contention";
  if (primary >= 0) {
    EXPECT_EQ(close(primary), 0);
  }
  EXPECT_EQ(close(keeper), 0);
}

// Compare the route with the file the kernel actually installed. Either
// thread may win. Check both the contested slot and a copy made during the
// race, which may legitimately name a different file from the final slot.
TEST(InterposerDupTest, KfdOverwriteRaceKeepsRoutingConsistent) {
  const int slot = open_kfd();
  ASSERT_GE(slot, 0);
  const int kfd = dup(slot);
  ASSERT_GE(kfd, 0);
  const int ordinary = make_sized_memfd(4096);
  ASSERT_GE(ordinary, 0);

  auto identity = [](int fd) {
    struct stat st {};
    EXPECT_EQ(fstatat(fd, "", &st, AT_EMPTY_PATH), 0);
    return std::pair{st.st_dev, st.st_ino};
  };
  const auto kfd_file = identity(kfd);
  const auto ordinary_file = identity(ordinary);
  ASSERT_NE(kfd_file, ordinary_file);
  auto check = [&](int fd) {
    const auto file = identity(fd);
    ASSERT_TRUE(file == kfd_file || file == ordinary_file);
    EXPECT_EQ(kfd_version_ok(fd), file == kfd_file);
  };

  for (int i = 0; i < 128; ++i) {
    SCOPED_TRACE(i);
    std::barrier start(2);
    int worker_result = -1;
    std::thread worker([&] {
      start.arrive_and_wait();
      worker_result = dup2((i & 1) ? ordinary : kfd, slot);
    });
    start.arrive_and_wait();
    const int replaced = dup3((i & 1) ? kfd : ordinary, slot, O_CLOEXEC);
    const int copy = (i & 2) ? dup(slot) : fcntl(slot, F_DUPFD_CLOEXEC, 0);
    worker.join();
    ASSERT_EQ(worker_result, slot);
    ASSERT_EQ(replaced, slot);
    ASSERT_GE(copy, 0);
    check(slot);
    check(copy);
    EXPECT_EQ(close(copy), 0);
  }
  // Independent daemon opens have distinct eventfds. A GET_VERSION
  // overlapping replacement must always capture one of the two routes.
  const int other = open_kfd();
  ASSERT_GE(other, 0);
  ASSERT_EQ(dup2(other, slot), slot);
  std::barrier start(2);
  std::jthread writer([&] {
    start.arrive_and_wait();
    for (int i = 0; i < 512; ++i) {
      EXPECT_EQ(dup2(i % 2 ? other : kfd, slot), slot);
    }
  });
  start.arrive_and_wait();
  for (int i = 0; i < 128; ++i) {
    EXPECT_TRUE(kfd_version_ok(slot));
  }
  writer.join();
  EXPECT_EQ(close(other), 0);
  EXPECT_EQ(close(slot), 0);
  EXPECT_EQ(close(kfd), 0);
  EXPECT_EQ(close(ordinary), 0);
}

// The daemon prefers the top 64 fd numbers. Filling that range must
// still allow new opens, and actual exhaustion must preserve errno and
// every live descriptor without reconnecting or falling back to local KFD.
TEST(InterposerDupTest, KfdOpenAndDupPreserveRoutingOnExhaustion) {
  struct rlimit saved {};
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &saved), 0);
  if (saved.rlim_cur < 128) {
    GTEST_SKIP() << "requires room for 80 simultaneous opens";
  }
  const char *dir = getenv("ROCJITSU_INVOCATION_DIR");
  if (dir && access((std::string(dir) + "/daemon.sock").c_str(), F_OK) == 0) {
    const int last = open("/dev/null", O_RDONLY | O_CLOEXEC);
    ASSERT_GE(last, 0);
    ASSERT_EQ(close(last), 0);
    const rlimit one{static_cast<rlim_t>(last + 1), saved.rlim_max};
    ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &one), 0);
    const int result = open_kfd();
    const int error = errno;
    ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &saved), 0);
    EXPECT_EQ(result, -1);
    EXPECT_EQ(error, EMFILE);
  }
  std::array<int, 80> fds;
  for (int &fd : fds) {
    fd = open_kfd();
    ASSERT_GE(fd, 0);
    EXPECT_EQ(fcntl(fd, F_GETFD), FD_CLOEXEC);
  }
  std::sort(fds.begin(), fds.end());
  ASSERT_EQ(std::adjacent_find(fds.begin(), fds.end()), fds.end());
  int sockets[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sockets), 0);
  const int unused = dup(sockets[0]);
  ASSERT_GE(unused, 0);
  ASSERT_EQ(close(unused), 0);
  // A temporary socket pin must not make an invalid source valid.
  EXPECT_EQ(dup2(unused, sockets[0]), -1);
  EXPECT_EQ(errno, EBADF);
  std::vector<int> fillers;
  {
    RestoreLimit restore{saved};
    auto limited = saved;
    limited.rlim_cur = std::max(32, sockets[0] + 1); // Keep the fixed target in range.
    ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limited), 0);
    for (;;) {
      int fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
      if (fd < 0) {
        ASSERT_EQ(errno, EMFILE);
        break;
      }
      fillers.push_back(fd);
    }
    EXPECT_EQ(dup(fds.front()), -1);
    EXPECT_EQ(errno, EMFILE);
    EXPECT_EQ(open_kfd(), -1);
    EXPECT_EQ(errno, EMFILE);
    // Native fixed duplication needs no spare descriptor.
    EXPECT_EQ(dup2(fds.front(), sockets[0]), sockets[0]);
  }
  EXPECT_TRUE(kfd_version_ok(sockets[0]));
  EXPECT_EQ(close(sockets[0]), 0);
  EXPECT_EQ(close(sockets[1]), 0);
  for (int fd : fillers) {
    EXPECT_EQ(close(fd), 0);
  }
  for (int fd : fds) {
    EXPECT_TRUE(kfd_version_ok(fd));
    EXPECT_EQ(close(fd), 0);
  }
}

TEST(InterposerDupTest, KfdOpenFallsBackWhenHighSlotsAreFull) {
  constexpr int high = 4096;
  rlimit saved{};
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &saved), 0);
  if (saved.rlim_max <= high) {
    GTEST_SKIP() << "requires the preferred backing range";
  }
  // First open may raise the soft limit. Lower both limits only in a fresh process.
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  ASSERT_EXIT(
      {
        rlimit limited{};
        limited.rlim_cur = limited.rlim_max = high + 1;
        const int fd = open("/dev/null", O_RDONLY);
        if (setrlimit(RLIMIT_NOFILE, &limited) != 0 || fcntl(fd, F_DUPFD_CLOEXEC, high) != high) {
          _exit(1);
        }
        const int kfd = open_kfd();
        _exit(kfd >= 0 && kfd_version_ok(kfd) && close(kfd) == 0 ? 0 : 2);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST(InterposerDupTest, KfdDuplicatesDoNotNeedNewIdentityRegistrations) {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  const int target = open("/dev/null", O_RDONLY | O_CLOEXEC);
  ASSERT_GE(target, 0);
  std::jthread worker([&] {
    rocjitsu::test::set_syscall_error(SYS_epoll_ctl, ENOSPC);
    const int alias = dup(kfd);
    ASSERT_GE(alias, 0);
    EXPECT_TRUE(kfd_version_ok(alias));
    ASSERT_EQ(dup2(alias, target), target);
    EXPECT_TRUE(kfd_version_ok(target));
    EXPECT_EQ(close(alias), 0);
  });
  worker.join();
  EXPECT_TRUE(kfd_version_ok(target));
  EXPECT_EQ(close(target), 0);
  EXPECT_EQ(close(kfd), 0);
}

static void check_one_vacant_slot() {
  const int first = open_kfd();
  ASSERT_GE(first, 0);
  ASSERT_EQ(close(first), 0);
  rlimit saved{};
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &saved), 0);
  RestoreLimit restore{saved};
  auto bounded = saved;
  bounded.rlim_cur = std::min<rlim_t>(bounded.rlim_cur, 64);
  ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &bounded), 0);
  std::vector<int> fillers;
  for (;;) {
    const int fd = open("/dev/null", O_RDONLY);
    if (fd < 0) {
      break;
    }
    fillers.push_back(fd);
  }
  ASSERT_EQ(errno, EMFILE);
  ASSERT_FALSE(fillers.empty());
  const int slot = fillers.back();
  fillers.pop_back();
  ASSERT_EQ(close(slot), 0);
  ASSERT_EQ(open_kfd(), slot);
  EXPECT_TRUE(kfd_version_ok(slot));
  ASSERT_FALSE(fillers.empty());
  ASSERT_EQ(dup2(slot, fillers.back()), fillers.back());
  EXPECT_TRUE(kfd_version_ok(fillers.back()));
  FILE *stream = fdopen(slot, "r");
  ASSERT_NE(stream, nullptr);
  ASSERT_EQ(fclose(stream), 0);
  ASSERT_EQ(eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK), slot);
  EXPECT_FALSE(kfd_version_ok(slot));
  EXPECT_EQ(close(slot), 0);
  for (int fd : fillers) {
    EXPECT_EQ(close(fd), 0);
  }
}

TEST(InterposerDupTest, OneVacantSlotPreservesKfdIdentity) {
  ASSERT_NO_FATAL_FAILURE(check_one_vacant_slot());
  // Keep all other fcntl commands available. Older kernels reject only
  // the open-file-description query, even when the fd table is full.
  std::jthread legacy([] {
    rocjitsu::test::set_syscall_error(SYS_fcntl, EINVAL, 1027 /* F_DUPFD_QUERY */);
    check_one_vacant_slot();
  });
}

TEST(InterposerDupTest, LegacyProbeSurvivesLoweringLimitToLastPublicSlot) {
  std::jthread legacy([] {
    rocjitsu::test::set_syscall_error(SYS_fcntl, EINVAL, 1027 /* F_DUPFD_QUERY */);
    const int low = open("/dev/null", O_RDONLY);
    ASSERT_GE(low, 0);
    const int target = open("/dev/null", O_RDONLY);
    ASSERT_GE(target, 0);
    const int kfd = open_kfd();
    ASSERT_GT(kfd, target);
    rlimit saved{};
    ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &saved), 0);
    {
      RestoreLimit restore{saved};
      auto limited = saved;
      limited.rlim_cur = kfd + 1;
      ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limited), 0);
      EXPECT_TRUE(kfd_version_ok(kfd));
      EXPECT_EQ(dup2(kfd, target), target);
      EXPECT_TRUE(kfd_version_ok(target));
      // Both aliases are now below the reserved probe. No fd is free.
      limited.rlim_cur = target + 1;
      ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limited), 0);
      EXPECT_TRUE(kfd_version_ok(target));
      ASSERT_EQ(dup2(target, low), low);
      EXPECT_TRUE(kfd_version_ok(low));
      auto *stream = fdopen(low, "r");
      ASSERT_NE(stream, nullptr);
      ASSERT_EQ(fclose(stream), 0);
      ASSERT_EQ(eventfd(0, EFD_CLOEXEC), low);
      EXPECT_FALSE(kfd_version_ok(low));
    }
    // Either of the two private probe descriptors can itself be the
    // target. There is no room to reconstruct the pair under this limit.
    for (int offset : {1, 2}) {
      ASSERT_TRUE(kfd_version_ok(kfd));
      const int probe = kfd - offset;
      ASSERT_GT(probe, target);
      {
        RestoreLimit restore{saved};
        auto limited = saved;
        limited.rlim_cur = kfd + 1;
        ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limited), 0);
        ASSERT_EQ(dup2(kfd, probe), probe);
        EXPECT_TRUE(kfd_version_ok(kfd));
        EXPECT_TRUE(kfd_version_ok(probe));
      }
      EXPECT_EQ(close(probe), 0);
    }
    kfd_ioctl_create_event_args event{};
    event.event_type = KFD_IOC_EVENT_SIGNAL;
    event.auto_reset = 1;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_CREATE_EVENT, &event), 0);
    for (int offset : {1, 2}) {
      ASSERT_TRUE(kfd_version_ok(kfd));
      const int probe = kfd - offset;
      ASSERT_EQ(dup2(low, probe), probe);
      // A stream flushing on an unrelated pending target prevents
      // rebuilding the pair. Exercise that open error on the notifier.
      std::jthread([&] {
        rocjitsu::test::set_syscall_error(SYS_openat, EBUSY);
        EXPECT_FALSE(kfd_version_ok(probe));
        kfd_ioctl_set_event_args signal{};
        signal.event_id = event.event_id;
        EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_SET_EVENT, &signal), 0);
      }).join();
      EXPECT_EQ(close(probe), 0);
      kfd_event_data data{};
      data.event_id = event.event_id;
      kfd_ioctl_wait_events_args wait{};
      wait.events_ptr = reinterpret_cast<uint64_t>(&data);
      wait.num_events = 1;
      EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_WAIT_EVENTS, &wait), 0);
      EXPECT_EQ(wait.wait_result, KFD_IOC_WAIT_RESULT_COMPLETE);
    }
    kfd_ioctl_destroy_event_args destroy{};
    destroy.event_id = event.event_id;
    EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_DESTROY_EVENT, &destroy), 0);
    EXPECT_EQ(close(low), 0);
    EXPECT_EQ(close(kfd), 0);
    EXPECT_EQ(close(target), 0);
  });
}

// With exceptions disabled a cancelled libc close cannot unwind an
// interposer lock, an in-flight socket marker or a detached KFD reference.
TEST(InterposerDupTest, CancelledClosePreservesDescriptorRouting) {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  int sockets[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sockets), 0);
  const int alias = dup(kfd);
  ASSERT_GE(alias, 0);
  for (int target : {sockets[0], alias}) {
    pthread_t worker;
    ASSERT_EQ(pthread_create(
                  &worker, nullptr,
                  [](void *arg) -> void * {
                    pthread_cancel(pthread_self());
                    close(*static_cast<int *>(arg));
                    return nullptr;
                  },
                  &target),
              0);
    void *result = nullptr;
    ASSERT_EQ(pthread_join(worker, &result), 0);
    ASSERT_EQ(result, PTHREAD_CANCELED);
    ASSERT_GE(fcntl(target, F_GETFD), 0);
    if (target == alias) {
      ASSERT_TRUE(kfd_version_ok(alias));
    }
    ASSERT_EQ(dup2(kfd, target), target);
    EXPECT_TRUE(kfd_version_ok(target));
    EXPECT_EQ(close(target), 0);
  }
  EXPECT_EQ(close(sockets[1]), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, CancelledFirstOpenDoesNotStrandInitialization) {
  pthread_t worker;
  ASSERT_EQ(pthread_create(
                &worker, nullptr,
                [](void *) -> void * {
                  pthread_cancel(pthread_self());
                  open_kfd();
                  return nullptr;
                },
                nullptr),
            0);
  void *result = nullptr;
  ASSERT_EQ(pthread_join(worker, &result), 0);
  EXPECT_EQ(result, PTHREAD_CANCELED);
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  EXPECT_TRUE(kfd_version_ok(kfd));
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, CancelledRenderFallbackLeavesDescriptorOperationsAvailable) {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  const std::string node = "/dev/dri/renderD" + std::to_string(configured_drm_render_minor());
  pthread_t worker;
  ASSERT_EQ(pthread_create(
                &worker, nullptr,
                [](void *arg) -> void * {
                  rocjitsu::test::set_syscall_error(SYS_memfd_create, ENOSYS);
                  pthread_cancel(pthread_self());
                  open(static_cast<const char *>(arg), O_RDWR | O_CLOEXEC);
                  return nullptr;
                },
                const_cast<char *>(node.c_str())),
            0);
  void *result = nullptr;
  ASSERT_EQ(pthread_join(worker, &result), 0);
  ASSERT_EQ(result, PTHREAD_CANCELED);
  const int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

static void check_cancelled_mapping(int fd, bool require_mapping) {
  struct Attempt {
    int fd;
    bool mapped = false;
    bool finished = false;
  } attempt{fd};
  pthread_t worker;
  ASSERT_EQ(pthread_create(
                &worker, nullptr,
                [](void *arg) -> void * {
                  pthread_cancel(pthread_self());
                  auto &state = *static_cast<Attempt *>(arg);
                  void *view = mmap(nullptr, 4096, PROT_READ, MAP_SHARED, state.fd, 0);
                  state.mapped = view != MAP_FAILED && munmap(view, 4096) == 0;
                  state.finished = true;
                  pthread_testcancel();
                  return nullptr;
                },
                &attempt),
            0);
  void *result = nullptr;
  ASSERT_EQ(pthread_join(worker, &result), 0);
  EXPECT_EQ(result, PTHREAD_CANCELED);
  EXPECT_TRUE(attempt.finished);
  if (require_mapping) {
    EXPECT_TRUE(attempt.mapped);
  }
}

TEST(InterposerDupTest, CancelledMappingReleasesInternalKfdPin) {
  const auto refs =
      reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "rj_interposer_test_local_ref_count"));
  ASSERT_NE(refs, nullptr);
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  const int baseline = refs();
  check_cancelled_mapping(kfd, /*require_mapping=*/false);
  EXPECT_EQ(refs(), baseline);
  EXPECT_EQ(close(kfd), 0);
  EXPECT_EQ(refs(), baseline - 1);
}

// Open the worker's syscall file before vacating descriptors. Stream
// operations in a sanitizer build can themselves acquire the vacant slot.
class WorkerSyscall {
public:
  void attach() { state_.store(open("/proc/thread-self/syscall", O_RDONLY | O_CLOEXEC)); }

  ~WorkerSyscall() {
    if (int fd = state_.load(); fd >= 0) {
      close(fd);
    }
  }

  // Return the first argument, e.g. the fd of a blocked connect.
  long wait_for(long expected, bool fifo = false) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
      if (int fd = state_.load(); fd >= 0) {
        char data[256];
        const auto n = pread(fd, data, sizeof(data) - 1, 0);
        if (n > 0) {
          data[n] = '\0';
          long number;
          unsigned long arg, path, flags;
          int fields = sscanf(data, "%ld %lx %lx %lx", &number, &arg, &path, &flags);
          if (fields >= 2 && number == expected &&
              (!fifo || (fields == 4 && (flags & O_CLOEXEC) &&
                         !(flags & (O_PATH | O_CREAT | O_NONBLOCK))))) {
            return static_cast<long>(arg);
          }
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return -1;
  }

private:
  std::atomic<int> state_{-1};
};

// A peer wait reserves a descriptor in the kernel without making it
// observable with F_GETFD. Exercise local and daemon startup and allocation.
void check_fifo_open_with_vacancy(bool (*has_marker)()) {
  rocjitsu::test::ScopedTempDirectory dir;
  ASSERT_TRUE(dir.initialize("rj-fifo-"));
  const auto path = dir.path() + "/fifo";
  ASSERT_EQ(mkfifo(path.c_str(), 0600), 0);
  const int input = dup(STDIN_FILENO);
  ASSERT_GE(input, 3);
  const int directory = open(dir.path().c_str(), O_RDONLY | O_DIRECTORY);
  ASSERT_GE(directory, 3);
  // Drop a kernel reservation between the guard and installation.
  // The peer and reader bypass the hooks to order the release exactly.
  if (auto acquire = reinterpret_cast<int (*)(void (*)(int, void *), void *)>(
          dlsym(RTLD_DEFAULT, "rj_interposer_test_private_acquisition"))) {
    using Hook = void (*)(void (*)(int, void *), void *);
    const auto next = reinterpret_cast<Hook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
    ASSERT_NE(next, nullptr);
    WorkerSyscall state;
    std::barrier start(2);
    std::jthread reader([&] {
      state.attach();
      start.arrive_and_wait();
      start.arrive_and_wait();
      const int fd = syscall(SYS_openat, AT_FDCWD, path.c_str(), O_RDONLY | O_CLOEXEC);
      EXPECT_EQ(fd, STDIN_FILENO);
      syscall(SYS_close, fd);
    });
    start.arrive_and_wait();
    EXPECT_EQ(close(STDIN_FILENO), 0);
    start.arrive_and_wait();
    EXPECT_NE(state.wait_for(SYS_openat, true), -1);
    auto finish = [&] {
      const int peer = syscall(SYS_openat, AT_FDCWD, path.c_str(), O_RDWR | O_NONBLOCK);
      reader.join();
      syscall(SYS_close, peer);
    };
    next([](int, void *p) { (*static_cast<decltype(finish) *>(p))(); }, &finish);
    int calls = 0;
    const int result = acquire(
        [](int fd, void *p) {
          if (!(*static_cast<int *>(p))++) {
            EXPECT_EQ(fd, STDIN_FILENO);
          } else {
            EXPECT_GT(fd, STDERR_FILENO);
          }
        },
        &calls);
    next(nullptr, nullptr);
    if (reader.joinable()) {
      finish();
    }
    EXPECT_EQ(calls, 2);
    EXPECT_GT(result, STDERR_FILENO);
    EXPECT_EQ(fcntl(STDIN_FILENO, F_GETFD), -1);
    EXPECT_EQ(dup2(input, STDIN_FILENO), STDIN_FILENO);
  }
  enum Entry { Stream, Open, At, Reopen, NoCancel, Wide, Reused };
  for (auto api : {Reused, Stream, Open, At, Reopen, NoCancel, Wide}) {
#ifdef RJ_TEST_ASAN
    // On glibc even standalone fopen("/dev/null", "r,ccs=UTF-8") and
    // fclose leak two conversion records. Exercise this mode in release.
    if (api == Wide) {
      continue;
    }
#endif
    WorkerSyscall state;
    std::barrier start(2);
    FILE *fifo = nullptr;
    std::jthread reader([&] {
      state.attach();
      start.arrive_and_wait();
      start.arrive_and_wait();
      if (api == Reopen) {
        rocjitsu::test::set_syscall_error(SYS_memfd_create, ENOSYS);
        fifo = freopen64(path.c_str(), "rme", fdopen(STDIN_FILENO, "r"));
      } else if (api == Stream || api == Wide || api == NoCancel || api == Reused) {
        const char *mode = api == Wide ? "re,ccs=UTF-8" : api == NoCancel ? "rce" : "re";
        fifo = fopen(path.c_str(), mode);
      } else {
        const int flags = O_RDONLY | O_CLOEXEC;
        const int fd = api == Open ? open(path.c_str(), flags) : openat(directory, "fifo", flags);
        fifo = fd >= 0 ? fdopen(fd, "r") : nullptr;
      }
    });
    start.arrive_and_wait();
    const int other = dup(input);
    EXPECT_GE(other, 3);
    if (api != Reopen) {
      EXPECT_EQ(close(STDIN_FILENO), 0);
    }
    auto release = [&] {
      start.arrive_and_wait();
      EXPECT_NE(state.wait_for(SYS_openat, true), -1);
    };
    // The local test can pause an unrelated redirect through FIFO entry.
    // The daemon launcher uses the production library without this hook.
    using Hook = void (*)(void (*)(int, void *), void *);
    const auto hook = reinterpret_cast<Hook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
    if (hook && other >= 3 && api != Reopen) {
      hook([](int, void *p) { (*static_cast<decltype(release) *>(p))(); }, &release);
      EXPECT_EQ(dup2(input, other), other);
    } else {
      release();
    }
    EXPECT_EQ(close(other), 0);
    if (api == Reused) {
      EXPECT_EQ(fcntl(STDIN_FILENO, F_GETFD), -1);
      EXPECT_EQ(errno, EBADF);
      EXPECT_EQ(open("/dev/zero", O_RDONLY), other);
      // Fork before the first GPU open or any lookup of the reused slot.
      const pid_t child = fork();
      if (child == 0) {
        char byte = 'X';
        _exit(read(other, &byte, 1) == 1 && byte == 0 ? 0 : 1);
      }
      EXPECT_GT(child, 0);
      if (child > 0) {
        int status = -1;
        EXPECT_EQ(waitpid(child, &status, 0), child);
        EXPECT_EQ(status, 0);
      }
      const int copy = dup(other);
      EXPECT_GE(copy, 3);
      if (copy >= 0) {
        EXPECT_EQ(close(copy), 0);
      }
      EXPECT_EQ(close(other), 0);
      EXPECT_EQ(fcntl(other, F_GETFD), -1);
      EXPECT_EQ(open("/dev/zero", O_RDONLY), other);
    }
    const int kfd = open_kfd();
    kfd_ioctl_alloc_memory_of_gpu_args alloc{};
    alloc.size = 4096;
    alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    const bool allocated = kfd >= 0 && read_gpu_id(alloc.gpu_id) &&
                           ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc) == 0;
    if (allocated && api == Reused) {
      if (has_marker) {
        EXPECT_TRUE(has_marker());
      }
      kfd_ioctl_export_dmabuf_args export_args{};
      export_args.handle = alloc.handle;
      const int exported = ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &export_args);
      EXPECT_EQ(exported, 0);
      if (exported == 0) {
        close(export_args.dmabuf_fd);
      }
      if (!has_marker) { // GEM creation requires the local simulator.
        const int render = open_drm_render();
        EXPECT_GE(render, 0);
        if (render >= 0) {
          drm_amdgpu_gem_create gem{};
          gem.in.bo_size = gem.in.alignment = 4096;
          gem.in.domains = AMDGPU_GEM_DOMAIN_GTT;
          const int created = ioctl(render, DRM_IOCTL_AMDGPU_GEM_CREATE, &gem);
          EXPECT_EQ(created, 0);
          if (!created) {
            EXPECT_EQ(gem_close(render, gem.out.handle), 0);
          }
          close(render);
        }
      }
    }
    const int peer = open(path.c_str(), O_RDWR | O_NONBLOCK);
    EXPECT_GE(peer, 0);
    reader.join();
    EXPECT_NE(fifo, nullptr);
    if (fifo) {
      EXPECT_EQ(write(peer, "F", 1), 1);
      EXPECT_EQ(fileno(fifo), STDIN_FILENO);
      EXPECT_EQ(fcntl(fileno(fifo), F_GETFD), FD_CLOEXEC);
      if (api == Wide) {
        EXPECT_GT(fwide(fifo, 0), 0);
        EXPECT_EQ(fgetwc(fifo), static_cast<wint_t>(L'F'));
      } else {
        EXPECT_EQ(fgetc(fifo), 'F');
      }
      EXPECT_EQ(fclose(fifo), 0);
    }
    EXPECT_EQ(close(peer), 0);
    if (api == Reused) {
      char byte = 'X';
      EXPECT_EQ(read(other, &byte, 1), 1);
      EXPECT_EQ(byte, 0);
      EXPECT_EQ(close(other), 0);
    }
    EXPECT_TRUE(allocated);
    if (allocated) {
      kfd_ioctl_free_memory_of_gpu_args freed{};
      freed.handle = alloc.handle;
      EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
    }
    if (kfd >= 0) {
      EXPECT_EQ(close(kfd), 0);
    }
    EXPECT_EQ(fcntl(STDIN_FILENO, F_GETFD), -1);
    EXPECT_EQ(dup2(input, STDIN_FILENO), STDIN_FILENO);
  }
  EXPECT_EQ(close(directory), 0);
#ifndef RJ_TEST_UBSAN_VPTR
  enum Capacity { One, Two, TwoWithStdout };
  for (auto capacity : {One, Two, TwoWithStdout}) {
    const bool pipe_during_wait = capacity != One;
    const int out = dup(STDOUT_FILENO);
    ASSERT_GE(out, 3);
    // Leave a higher slot for the peer and, with stdout free, a second
    // slot so the application can connect a pipe. Restore capacity
    // before joining even if the peer couldn't connect under the limit.
    DescriptorLimitGuard occupied;
    ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &occupied.original), 0);
    WorkerSyscall state;
    std::barrier start(2);
    FILE *fifo = nullptr;
    std::jthread reader([&] {
      state.attach();
      start.arrive_and_wait();
      start.arrive_and_wait();
      fifo = fopen(path.c_str(), "re");
    });
    start.arrive_and_wait();
    auto limited = occupied.original;
    limited.rlim_cur = std::min<rlim_t>(64, limited.rlim_cur);
    EXPECT_EQ(setrlimit(RLIMIT_NOFILE, &limited), 0);
    for (int fd; (fd = syscall(SYS_dup, input)) >= 0;) {
      occupied.descriptors.push_back(fd);
    }
    for (int i = 0; i < 1 + pipe_during_wait && !occupied.descriptors.empty(); ++i) {
      syscall(SYS_close, occupied.descriptors.back());
      occupied.descriptors.pop_back();
    }
    EXPECT_EQ(close(STDIN_FILENO), 0);
    if (capacity == TwoWithStdout) {
      EXPECT_EQ(close(STDOUT_FILENO), 0);
    }
    start.arrive_and_wait();
    EXPECT_NE(state.wait_for(SYS_openat, true), -1);
    if (pipe_during_wait) {
      int fds[2];
      int rc = pipe2(fds, O_CLOEXEC);
      if (rc == 0) {
        close(fds[0]);
        close(fds[1]);
      }
      EXPECT_EQ(dup2(out, STDOUT_FILENO), STDOUT_FILENO);
      EXPECT_EQ(rc, 0);
      if (rc == 0 && capacity == TwoWithStdout) {
        EXPECT_EQ(fds[0], STDOUT_FILENO);
      }
    }
    int peer = open(path.c_str(), O_RDWR | O_NONBLOCK);
    EXPECT_EQ(setrlimit(RLIMIT_NOFILE, &occupied.original), 0);
    EXPECT_GE(peer, 0);
    if (peer < 0) {
      peer = open(path.c_str(), O_RDWR | O_NONBLOCK);
    }
    reader.join();
    EXPECT_NE(fifo, nullptr);
    if (fifo) {
      EXPECT_EQ(fileno(fifo), STDIN_FILENO);
      fclose(fifo);
    }
    close(peer);
    EXPECT_EQ(close(out), 0);
    EXPECT_EQ(dup2(input, STDIN_FILENO), STDIN_FILENO);
  }
#endif
  EXPECT_EQ(close(input), 0);

  const int saved = dup(STDOUT_FILENO);
  const int peer = open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
  ASSERT_GE(saved, 3);
  ASSERT_GE(peer, 3);
  FILE *old = fdopen(STDOUT_FILENO, "w");
  ASSERT_NE(old, nullptr);
  FILE *redirected = nullptr;
  std::jthread([&] {
    rocjitsu::test::set_syscall_error(SYS_statx, EIO);
    redirected = freopen(path.c_str(), "w", old);
  }).join();
  const int slot = redirected ? fileno(redirected) : -1;
  // Use the inherited number without relying on the returned FILE.
  const int status = system("printf F");
  if (redirected) {
    fclose(redirected);
  }
  ASSERT_EQ(dup2(saved, STDOUT_FILENO), STDOUT_FILENO);
  EXPECT_EQ(slot, STDOUT_FILENO);
  EXPECT_EQ(status, 0);
  char byte = 0;
  EXPECT_EQ(read(peer, &byte, 1), 1);
  EXPECT_EQ(byte, 'F');
  EXPECT_EQ(read(peer, &byte, 1), 0); // EOF requires closing every writer.
  EXPECT_EQ(close(saved), 0);
  EXPECT_EQ(close(peer), 0);
}

void check_standard_stream_races() {
  const int saved = fcntl(STDIN_FILENO, F_DUPFD_CLOEXEC, 3);
  ASSERT_GE(saved, 0);
  {
    FILE *stream = fdopen(STDIN_FILENO, "r");
    ASSERT_NE(stream, nullptr);
    static std::atomic<bool> notified;
    static_assert(decltype(notified)::is_always_lock_free);
    notified.store(false);
    struct sigaction action {
    }, prior{};
    action.sa_handler = +[](int) { notified.store(true); };
    sigemptyset(&action.sa_mask);
    ASSERT_EQ(sigaction(SIGUSR1, &action, &prior), 0);
    FILE *original = std::exchange(stdin, stream);
    WorkerSyscall state;
    std::atomic<int> phase{0};
    flockfile(stdin);
    std::jthread worker([&] {
      state.attach(); // Open the observer before creating the vacancy.
      phase.store(1);
      while (phase.load() != 2) {
        std::this_thread::yield();
      }
      EXPECT_EQ(fclose(stdin), EOF);
      EXPECT_EQ(errno, EBADF);
    });
    while (!phase.load()) {
      std::this_thread::yield();
    }
    EXPECT_EQ(close(STDIN_FILENO), 0);
    phase.store(2);
    EXPECT_GE(state.wait_for(SYS_nanosleep), 0);
    // Delivery must not depend on the holder releasing the FILE.
    EXPECT_EQ(pthread_kill(worker.native_handle(), SIGUSR1), 0);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!notified.load() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_TRUE(notified.load());
    const int client = open_kfd();
    EXPECT_TRUE(kfd_version_ok(client));
    funlockfile(stdin);
    worker.join();
    EXPECT_EQ(sigaction(SIGUSR1, &prior, nullptr), 0);
    stdin = original;
    EXPECT_TRUE(kfd_version_ok(client));
    EXPECT_EQ(close(client), 0);
    EXPECT_EQ(fcntl(STDIN_FILENO, F_GETFD), -1);
    EXPECT_EQ(dup2(saved, STDIN_FILENO), STDIN_FILENO);
  }
  EXPECT_EQ(close(saved), 0);

  {
    VacantOutput output;
    ASSERT_TRUE(output.prepare());
    auto *original = stdout;
    stdout = std::exchange(output.pending, nullptr);
    const int result = fclose(stdout);
    const int error = errno;
    stdout = original;
    EXPECT_EQ(result, EOF);
    EXPECT_EQ(error, EBADF);
  }

  // A global flush must never reach the RPC socket.
  const int output = fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, 3);
  ASSERT_GE(output, 0);
  ASSERT_EQ(fflush(stdout), 0);
  ASSERT_EQ(close(STDOUT_FILENO), 0);
  fputs("pending", stdout);
  const int client = open_kfd();
  const bool before = kfd_version_ok(client);
  (void)fflush(nullptr);
  const bool flushed = kfd_version_ok(client);
  const int closed = close(client);
  EXPECT_EQ(dup2(output, STDOUT_FILENO), STDOUT_FILENO);
  EXPECT_EQ(close(output), 0);
  EXPECT_TRUE(before);
  EXPECT_TRUE(flushed);
  EXPECT_EQ(closed, 0);
}

void check_dup_during_stream_close() {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  FILE *stream = fopen("/dev/null", "r");
  ASSERT_NE(stream, nullptr);
  const int target = fileno(stream);
  WorkerSyscall state;
  flockfile(stream);
  std::jthread closer([&] {
    state.attach();
    EXPECT_EQ(fclose(stream), 0);
  });
  EXPECT_GE(state.wait_for(SYS_futex), 0);
  EXPECT_EQ(dup2(kfd, target), target);
  EXPECT_EQ(close(kfd), 0);
  funlockfile(stream);
  closer.join();
  EXPECT_EQ(fcntl(target, F_GETFD), -1);
  EXPECT_EQ(errno, EBADF);
}

void check_child_stream_close(bool socket_reuse, bool (*has_marker)(), const char *path) {
  // pclose closes the slot before waiting for its child. Keep an
  // unrelated FILE in that slot while the last KFD reference retires.
  int gate[2];
  ASSERT_EQ(pipe(gate), 0);
  ASSERT_EQ(fcntl(gate[1], F_SETFD, FD_CLOEXEC), 0);
  const auto command = "read token </proc/self/fd/" + std::to_string(gate[0]);
  FILE *child = popen(command.c_str(), "r");
  ASSERT_NE(child, nullptr);
  const int slot = fileno(child);
  const int last = open_kfd();
  ASSERT_GE(last, 0);
  WorkerSyscall state;
  if (socket_reuse) {
    flockfile(child);
  } else {
    ASSERT_EQ(dup2(last, slot), slot);
    ASSERT_EQ(close(last), 0);
  }
  int status = -1;
  std::jthread waiter([&] {
    if (socket_reuse) {
      state.attach();
    }
    status = pclose(child);
  });
  if (socket_reuse) {
    EXPECT_GE(state.wait_for(SYS_futex), 0);
    EXPECT_EQ(dup2(last, slot), slot);
    EXPECT_EQ(close(last), 0);
    funlockfile(child);
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (fcntl(slot, F_GETFD) >= 0 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  const int peer = socket_reuse ? socket(AF_UNIX, SOCK_STREAM, 0) : -1;
  FILE *replacement = socket_reuse ? nullptr : fopen(path, "r");
  EXPECT_EQ(write(gate[1], "x\n", 2), 2);
  EXPECT_EQ(close(gate[1]), 0);
  waiter.join();
  EXPECT_EQ(status, 0);
  EXPECT_EQ(close(gate[0]), 0);
  EXPECT_FALSE(has_marker());
  if (socket_reuse) {
    EXPECT_EQ(peer, slot);
    EXPECT_EQ(close(peer), 0);
  } else {
    ASSERT_NE(replacement, nullptr);
    EXPECT_EQ(fileno(replacement), slot);
    EXPECT_EQ(fclose(replacement), 0);
  }
}

TEST(InterposerDupTest, EventWaitAllowsThreadExitFromSignal) {
  const auto call =
      reinterpret_cast<int (*)(int, unsigned long, ...)>(dlsym(RTLD_DEFAULT, "ioctl"));
  ASSERT_NE(call, nullptr);
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  kfd_ioctl_create_event_args event{};
  event.event_type = KFD_IOC_EVENT_SIGNAL;
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_CREATE_EVENT, &event), 0);
  struct sigaction action {
  }, previous{};
  action.sa_handler = +[](int) { pthread_exit(nullptr); };
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSYS, &action, &previous), 0);
  for (bool cancel : {false, true}) {
    WorkerSyscall state;
    bool returned = false;
    std::jthread waiter([&] {
      state.attach();
      kfd_event_data data{};
      data.event_id = event.event_id;
      kfd_ioctl_wait_events_args args{};
      args.num_events = 1;
      args.events_ptr = reinterpret_cast<uint64_t>(&data);
      args.timeout = 10000;
      (void)call(kfd, AMDKFD_IOC_WAIT_EVENTS, &args);
      returned = true;
    });
    // Both the local event wait and the delay between daemon polls use a condition variable.
    const bool sleeping = state.wait_for(SYS_futex) >= 0;
    EXPECT_TRUE(sleeping);
    if (sleeping) {
      if (cancel) {
        EXPECT_EQ(pthread_cancel(waiter.native_handle()), 0);
      } else {
        EXPECT_EQ(pthread_kill(waiter.native_handle(), SIGSYS), 0);
      }
    }
    waiter.join();
    EXPECT_FALSE(returned);
    EXPECT_TRUE(kfd_version_ok(kfd));
  }
  EXPECT_EQ(sigaction(SIGSYS, &previous, nullptr), 0);
  EXPECT_EQ(close(kfd), 0);
}

// An abandoned debugger request has a notifier pin as well as a route.
// The published monitor reports connection loss when the transport
// shuts down the stream with an outstanding reply.
void cancel_debugger_request(int listener) {
  alarm(10);
  WorkerSyscall state;
  std::thread worker([&] {
    state.attach();
    const int fd = open_kfd();
    kfd_runtime_info info{};
    kfd_ioctl_dbg_trap_args dbg{};
    dbg.op = KFD_IOC_DBG_TRAP_ENABLE;
    dbg.pid = static_cast<uint32_t>(getpid());
    dbg.enable.rinfo_ptr = reinterpret_cast<uint64_t>(&info);
    dbg.enable.rinfo_size = sizeof(info);
    dbg.enable.dbg_fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    (void)ioctl(fd, AMDKFD_IOC_DBG_TRAP, &dbg);
    _exit(2);
  });
  const int peer = accept4(listener, nullptr, nullptr, SOCK_CLOEXEC);
  rocjitsu::RpcHeader header{};
  if (peer < 0 || !rocjitsu::rpc_recv_exact(peer, &header, sizeof(header)) ||
      header.opcode != rocjitsu::RPC_HANDSHAKE) {
    _exit(3);
  }
  rocjitsu::RpcHandshakeResponse reply{};
  reply.version = rocjitsu::kRpcProtocolVersion;
  header.payload_bytes = sizeof(reply);
  if (!rocjitsu::rpc_send_exact(peer, &header, sizeof(header)) ||
      !rocjitsu::rpc_send_exact(peer, &reply, sizeof(reply)) ||
      !rocjitsu::rpc_recv_exact(peer, &header, sizeof(header)) ||
      header.opcode != rocjitsu::RPC_IOCTL || state.wait_for(SYS_recvmsg) < 0 ||
      pthread_cancel(worker.native_handle()) != 0) {
    _exit(4);
  }
  worker.join();
  for (;;) {
    pause();
  }
}

// Withhold a single reply. Exit the retiring thread while the peer
// is stalled, then resume service and check the surviving connection.
static void check_daemon_retirement(int listener) {
  enum class Wait {
    StartupFailure,
    Open,
    Share,
    Source,
    Target,
    Stream,
    Pin,
    Ioctl,
    Unmap,
    LastUnmap,
    LastTrap,
    Events,
    EarlyTarget,
    EarlyStream,
    EarlyPin,
    None
  };
  struct sigaction action {
  }, previous{}, trap{};
  action.sa_handler = +[](int) { pthread_exit(PTHREAD_CANCELED); };
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGUSR1, &action, &previous), 0);
  ASSERT_EQ(sigaction(SIGSYS, &action, &trap), 0);
  using Hook = void (*)(void (*)(int, void *), void *);
  auto next = reinterpret_cast<Hook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  auto borrow = reinterpret_cast<Hook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_borrowed"));
  ASSERT_NE(next, nullptr);
  ASSERT_NE(borrow, nullptr);
  for (Wait wait :
       {Wait::StartupFailure, Wait::Open, Wait::Share, Wait::Source, Wait::Target, Wait::Stream,
        Wait::Pin, Wait::Ioctl, Wait::Unmap, Wait::LastUnmap, Wait::LastTrap, Wait::Events,
        Wait::EarlyTarget, Wait::EarlyStream, Wait::EarlyPin}) {
    SCOPED_TRACE(static_cast<int>(wait));
    const bool early =
        wait == Wait::EarlyTarget || wait == Wait::EarlyStream || wait == Wait::EarlyPin;
    const bool pin = wait == Wait::Pin || wait == Wait::EarlyPin;
    const bool last_unmap = wait == Wait::LastUnmap || wait == Wait::LastTrap;
    std::binary_semaphore arrived{0}, resume{0}, reaped{0};
    constexpr std::array<uint64_t, 2> addresses{0x2000000000ULL, 0x2000010000ULL};
    std::atomic<int> waiting_peer{-1};
    auto await = [&] {
      if (arrived.try_acquire_for(std::chrono::seconds(5))) {
        return true;
      }
      ADD_FAILURE() << "retirement did not reach the peer";
      resume.release();
      if (int fd = waiting_peer.load(); fd >= 0) {
        shutdown(fd, SHUT_RDWR);
      }
      return false;
    };
    auto serve = [&](Wait stop) {
      const int peer = accept4(listener, nullptr, nullptr, SOCK_CLOEXEC);
      ASSERT_GE(peer, 0);
      struct Peer {
        int fd;
        ~Peer() { EXPECT_EQ(close(fd), 0); }
      } connection{peer};
      if (stop != Wait::None) {
        waiting_peer.store(peer);
      }
      std::array<uint64_t, addresses.size()> unmapped{};
      size_t count = 0;
      rocjitsu::RpcHeader request{};
      while (rocjitsu::rpc_recv_exact(peer, &request, sizeof(request))) {
        std::array<unsigned char, sizeof(rocjitsu::RpcGemVaRequest) +
                                      sizeof(rocjitsu::RpcMmapRequest) +
                                      sizeof(rocjitsu::RpcIoctlRequest) +
                                      sizeof(kfd_ioctl_wait_events_args) + sizeof(kfd_event_data)>
            body;
        ASSERT_LE(request.payload_bytes, body.size());
        ASSERT_TRUE(rocjitsu::rpc_recv_exact(peer, body.data(), request.payload_bytes));
        const auto reply = [&](const auto &data) {
          request.payload_bytes = sizeof(data);
          EXPECT_TRUE(rocjitsu::rpc_send_exact(peer, &request, sizeof(request)));
          EXPECT_TRUE(rocjitsu::rpc_send_exact(peer, &data, sizeof(data)));
        };
        const auto hold = [&] {
          arrived.release();
          EXPECT_TRUE(resume.try_acquire_for(std::chrono::seconds(15)));
          stop = Wait::None;
        };
        if (request.opcode == rocjitsu::RPC_HANDSHAKE) {
          rocjitsu::RpcHandshakeResponse hello{};
          hello.version = rocjitsu::kRpcProtocolVersion;
          reply(hello);
          if (stop == Wait::StartupFailure) {
            break; // Peer loss cannot turn a failed open into fatal disconnect.
          }
        } else if (request.opcode == rocjitsu::RPC_IOCTL) {
          if (stop == Wait::Events) {
            kfd_ioctl_wait_events_args events{};
            events.wait_result = KFD_IOC_WAIT_RESULT_TIMEOUT;
            reply(events);
            if (!count++) {
              arrived.release();
            }
            ASSERT_LT(count, 1000u);
            continue;
          }
          if (stop == Wait::Ioctl) {
            hold();
          }
          kfd_ioctl_get_version_args version{};
          version.major_version = KFD_IOCTL_MAJOR_VERSION;
          reply(version);
        } else if (request.opcode == rocjitsu::RPC_MMAP) {
          request.result = -EINVAL;
          reply(rocjitsu::RpcMmapResponse{});
        } else if (request.opcode == rocjitsu::RPC_GEM_VA) {
          rocjitsu::RpcGemVaRequest map{};
          ASSERT_EQ(request.payload_bytes, sizeof(map));
          std::memcpy(&map, body.data(), sizeof(map));
          if (stop == Wait::Unmap && map.operation == rocjitsu::RPC_GEM_VA_UNMAP) {
            hold();
          }
          if (last_unmap && map.operation == rocjitsu::RPC_GEM_VA_UNMAP) {
            // Both callers have exited. The retired socket must disconnect
            // even though we never send the unmap reply.
            pollfd event{peer, POLLIN, 0};
            EXPECT_EQ(poll(&event, 1, 5000), 1);
            char byte;
            EXPECT_EQ(recv(peer, &byte, 1, MSG_DONTWAIT), 0);
            break;
          }
          request.payload_bytes = 0;
          EXPECT_TRUE(rocjitsu::rpc_send_exact(peer, &request, sizeof(request)));
          if (map.operation == rocjitsu::RPC_GEM_VA_UNMAP) {
            EXPECT_EQ(map.map_size, 8192u);
            ASSERT_LT(count, unmapped.size());
            unmapped[count++] = map.va_address;
            if (count == unmapped.size()) {
              std::sort(unmapped.begin(), unmapped.end());
              EXPECT_EQ(unmapped, addresses);
              reaped.release();
            }
          }
        } else {
          ASSERT_EQ(request.opcode, rocjitsu::RPC_CLOSE);
          if (early) {
            ADD_FAILURE() << "thread exit waited for a new close reply";
            break;
          }
          if (stop != Wait::None) {
            EXPECT_NE(stop, Wait::Unmap);
            hold();
            char byte;
            EXPECT_EQ(recv(peer, &byte, 1, MSG_DONTWAIT), 0);
          } else {
            EXPECT_TRUE(rocjitsu::rpc_send_exact(peer, &request, sizeof(request)));
          }
          break;
        }
      }
      if (early) {
        arrived.release();
      }
    };
    std::jthread daemon(serve, wait == Wait::Share ? Wait::None : last_unmap ? Wait::Unmap : wait);
    if (wait == Wait::StartupFailure) {
      ASSERT_EQ(setenv("ROCJITSU_TEST_FAIL_UNMAPPER", "1", 1), 0);
      const int failed = open_kfd();
      const int error = errno;
      EXPECT_EQ(unsetenv("ROCJITSU_TEST_FAIL_UNMAPPER"), 0);
      EXPECT_EQ(failed, -1);
      EXPECT_EQ(error, EAGAIN);
      if (failed >= 0) {
        resume.release();
        close(failed);
      }
      continue;
    }
    if (wait == Wait::Open || wait == Wait::Share || wait == Wait::Events) {
      // Cover both first and subsequent opens. A surviving alias
      // keeps the connection live. An event wait alone cannot.
      int first = -1, alias = -1;
      std::jthread waiter;
      if (wait == Wait::Events) {
        alias = open_kfd();
        ASSERT_GE(alias, 0);
        waiter = std::jthread([&] {
          kfd_event_data data{};
          kfd_ioctl_wait_events_args args{};
          args.num_events = 1;
          args.events_ptr = reinterpret_cast<uint64_t>(&data);
          args.timeout = rocjitsu::kWaitEventsInfiniteMs;
          EXPECT_EQ(ioctl(alias, AMDKFD_IOC_WAIT_EVENTS, &args), 0);
          EXPECT_EQ(args.timeout, rocjitsu::kWaitEventsInfiniteMs);
        });
        ASSERT_TRUE(await());
      }
      auto interrupt = [&](int fd) {
        first = fd;
        if (wait == Wait::Share) {
          alias = dup(fd);
        }
        if (wait == Wait::Events) {
          EXPECT_EQ(close(alias), 0);
        }
        EXPECT_EQ(raise(SIGUSR1), 0);
      };
      auto open = [&] {
        next([](int fd, void *arg) { (*static_cast<decltype(interrupt) *>(arg))(fd); }, &interrupt);
        int fd = open_kfd();
        if (fd >= 0) {
          close(fd);
        }
      };
      pthread_t opener;
      ASSERT_EQ(pthread_create(
                    &opener, nullptr,
                    +[](void *arg) -> void * {
                      (*static_cast<decltype(open) *>(arg))();
                      return nullptr;
                    },
                    &open),
                0);
      timespec deadline{};
      clock_gettime(CLOCK_REALTIME, &deadline);
      deadline.tv_sec += 5;
      void *result = nullptr;
      const int joined = pthread_timedjoin_np(opener, &result, &deadline);
      EXPECT_EQ(joined, 0);
      if (joined) {
        resume.release();
        EXPECT_EQ(pthread_join(opener, nullptr), 0);
      }
      EXPECT_EQ(result, PTHREAD_CANCELED);
      EXPECT_GE(first, 0);
      EXPECT_EQ(fcntl(first, F_GETFD), -1);
      if (wait == Wait::Share) {
        EXPECT_GE(alias, 0);
        // Queue SIGSYS before the native close. The handler exits
        // when it is unblocked, with the same KFD file still open.
        std::jthread([&] {
          next(+[](int, void *) { EXPECT_EQ(raise(SIGSYS), 0); }, nullptr);
          (void)close(alias);
          ADD_FAILURE() << "closer survived the queued signal";
        }).join();
        EXPECT_TRUE(kfd_version_ok(alias));
        EXPECT_EQ(close(alias), 0);
      }
      continue;
    }
    // The listener thread already exists. The next open starts
    // exactly two workers. Observe their masks when one is polling
    // and the other is waiting for its first GEM reply.
    const auto threads = [] {
      std::vector<int> ids;
      if (DIR *dir = opendir("/proc/self/task")) {
        while (dirent *entry = readdir(dir)) {
          if (int tid = std::atoi(entry->d_name); tid > 0) {
            ids.push_back(tid);
          }
        }
        closedir(dir);
      }
      return ids;
    };
    auto prior = wait == Wait::Unmap ? threads() : std::vector<int>{};
    sigset_t before, after;
    ASSERT_EQ(pthread_sigmask(SIG_SETMASK, nullptr, &before), 0);
    const int kfd = open_kfd();
    ASSERT_GE(kfd, 0);
    ASSERT_EQ(pthread_sigmask(SIG_SETMASK, nullptr, &after), 0);
    EXPECT_EQ(sigismember(&after, SIGUSR1), sigismember(&before, SIGUSR1));
    std::vector<int> workers;
    if (wait == Wait::Unmap) {
      for (int tid : threads()) {
        if (std::find(prior.begin(), prior.end(), tid) == prior.end()) {
          workers.push_back(tid);
        }
      }
      EXPECT_EQ(workers.size(), 2u);
    }
    int target = kfd;
    if (pin || wait == Wait::Unmap || last_unmap) {
      target = open("/dev/dri/renderD128", O_RDWR);
      ASSERT_GE(target, 0);
      if (pin) {
        EXPECT_EQ(close(kfd), 0);
      } else {
        for (uint64_t address : addresses) {
          map_prime_for_retirement(target, address);
        }
      }
    }
    const int ordinary = open("/dev/null", O_RDONLY);
    ASSERT_GE(ordinary, 0);
    std::jthread query;
    if (wait == Wait::Ioctl) {
      query = std::jthread([&] { EXPECT_TRUE(kfd_version_ok(kfd)); });
      if (!await()) {
        return;
      }
    }
    auto retire = [&] {
      auto detach = +[](int, void *p) {
        FILE *stream = fdopen(*static_cast<int *>(p), "r");
        ASSERT_NE(stream, nullptr);
        EXPECT_EQ(fclose(stream), 0);
      };
      if (wait == Wait::EarlyTarget) {
        // First hook before the unlocked redirect, second after Linux
        // installed the new file but before route publication.
        next(
            +[](int, void *p) {
              (*static_cast<Hook *>(p))(
                  +[](int, void *) { pthread_exit(PTHREAD_CANCELED); }, nullptr);
            },
            &next);
      } else if (early) {
        // Exit after libc detaches the stream but before retirement.
        // In EarlyPin the mmap alias is the last counted file.
        next(+[](int, void *) { raise(SIGUSR1); }, nullptr);
      }
      if (wait == Wait::Source) {
        next(detach, &target);
        (void)dup2(target, ordinary);
      } else if (wait == Wait::Stream || wait == Wait::EarlyStream) {
        detach(0, &target);
      } else if (pin) {
        borrow(detach, &target);
        (void)mmap(nullptr, 4096, PROT_READ, MAP_SHARED, target, 0x100000000LL);
      } else {
        (void)dup2(ordinary, target);
      }
    };
    pthread_t worker;
    ASSERT_EQ(pthread_create(
                  &worker, nullptr,
                  +[](void *p) -> void * {
                    (*static_cast<decltype(retire) *>(p))();
                    return nullptr;
                  },
                  &retire),
              0);
    if (wait == Wait::Ioctl) {
      // Linux has installed /dev/null before the closer can wait
      // on the mutex owned by the outstanding ioctl.
      struct stat info {};
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (syscall(SYS_fstat, target, &info) == 0 && !S_ISCHR(info.st_mode) &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
      }
      EXPECT_TRUE(S_ISCHR(info.st_mode));
    } else if (!await()) {
      EXPECT_EQ(pthread_join(worker, nullptr), 0);
      return;
    }
    std::jthread reopened;
    int keep = wait == Wait::Unmap ? kfd : -1;
    if (wait == Wait::Target) {
      reopened = std::jthread(serve, Wait::None);
      keep = open_kfd();
      EXPECT_GE(keep, 0);
    }
    if (!early) {
      EXPECT_EQ(pthread_kill(worker, SIGUSR1), 0);
    }
    timespec deadline{};
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += 5;
    void *result = nullptr;
    int joined = pthread_timedjoin_np(worker, &result, &deadline);
    EXPECT_EQ(joined, 0);
    EXPECT_EQ(result, PTHREAD_CANCELED);
    if (!joined && wait == Wait::Unmap) {
      for (int tid : workers) {
        std::ifstream status("/proc/self/task/" + std::to_string(tid) + "/status");
        uint64_t mask = 0;
        for (std::string key; status >> key;) {
          if (key == "SigBlk:") {
            status >> std::hex >> mask;
            break;
          }
        }
        EXPECT_NE(mask & (uint64_t{1} << (SIGUSR1 - 1)), 0u);
      }
      int fd = dup(ordinary);
      EXPECT_GE(fd, 0);
      EXPECT_EQ(close(fd), 0);
    }
    int last = kfd;
    if (!joined && last_unmap) {
      // Closing the last KFD file now waits behind the orphan unmap.
      ASSERT_EQ(pthread_create(
                    &worker, nullptr,
                    +[](void *p) -> void * {
                      (void)close(*static_cast<int *>(p));
                      return nullptr;
                    },
                    &last),
                0);
      const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (syscall(SYS_fcntl, last, F_GETFD) >= 0 && std::chrono::steady_clock::now() < until) {
        std::this_thread::yield();
      }
      EXPECT_EQ(syscall(SYS_fcntl, last, F_GETFD), -1);
      EXPECT_EQ(pthread_kill(worker, wait == Wait::LastTrap ? SIGSYS : SIGUSR1), 0);
      clock_gettime(CLOCK_REALTIME, &deadline);
      deadline.tv_sec += 5;
      joined = pthread_timedjoin_np(worker, &result, &deadline);
      EXPECT_EQ(joined, 0);
      EXPECT_EQ(result, PTHREAD_CANCELED);
    }
    resume.release();
    if (joined != 0) {
      ASSERT_EQ(pthread_join(worker, nullptr), 0);
    }
    if (query.joinable()) {
      query.join();
    }
    if (wait == Wait::Unmap) {
      EXPECT_TRUE(reaped.try_acquire_for(std::chrono::seconds(5)));
    }
    if (keep >= 0) {
      EXPECT_TRUE(kfd_version_ok(keep));
      EXPECT_EQ(close(keep), 0);
    }
    if (wait == Wait::Target || wait == Wait::EarlyTarget || wait == Wait::Ioctl ||
        wait == Wait::Unmap || last_unmap) {
      EXPECT_EQ(close(target), 0);
    }
    EXPECT_EQ(close(ordinary), 0);
  }
  EXPECT_EQ(sigaction(SIGSYS, &trap, nullptr), 0);
  EXPECT_EQ(sigaction(SIGUSR1, &previous, nullptr), 0);
}

TEST(InterposerDupTest, CancelledDaemonWaitDisconnectsAndAllowsReopen) {
  // Act as a daemon that reads a request and keeps the connection open
  // without replying. Cancel only after the request reaches the peer.
  const char *dir = getenv(rocjitsu::kRpcInvocationDirEnv);
  ASSERT_NE(dir, nullptr);
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  const std::string path = std::string(dir) + "/daemon.sock";
  ASSERT_LT(path.size(), sizeof(addr.sun_path));
  std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
  const int listener = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  ASSERT_GE(listener, 0);
  ASSERT_EQ(bind(listener, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)), 0);
  ASSERT_EQ(listen(listener, 0), 0);
  ASSERT_EXIT(cancel_debugger_request(listener), ::testing::ExitedWithCode(EXIT_FAILURE),
              "daemon connection lost");
  auto client = [](void *arg) -> void * {
    if (arg) {
      static_cast<WorkerSyscall *>(arg)->attach();
    }
    const int fd = open_kfd();
    if (fd >= 0) {
      close(fd);
    }
    return nullptr;
  };
  auto cancel = [](pthread_t worker) {
    EXPECT_EQ(pthread_cancel(worker), 0);
    timespec deadline{};
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += 5;
    void *result = nullptr;
    const int joined = pthread_timedjoin_np(worker, &result, &deadline);
    EXPECT_EQ(joined, 0);
    EXPECT_EQ(result, PTHREAD_CANCELED);
    return joined == 0;
  };

  auto original_socket = [](int pin) {
    struct stat original {};
    if (pin < 0 || fstat(pin, &original) != 0) {
      return -1;
    }
    DIR *dir = opendir("/proc/self/fd");
    if (!dir) {
      return -1;
    }
    int result = -1;
    while (auto *entry = readdir(dir)) {
      const int fd = std::atoi(entry->d_name);
      struct stat st {};
      if (fd != pin && fstat(fd, &st) == 0 && st.st_dev == original.st_dev &&
          st.st_ino == original.st_ino) {
        result = fd;
        break;
      }
    }
    closedir(dir);
    return result;
  };
  // A single queued connection fills this listener. Observe the next
  // opener inside connect before cancelling it, without accepting either.
  const int queued = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  ASSERT_GE(queued, 0);
  ASSERT_EQ(connect(queued, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)), 0);
  for (bool replace : {false, true}) {
    WorkerSyscall state;
    pthread_t opener;
    ASSERT_EQ(pthread_create(&opener, nullptr, client, &state), 0);
    const int connecting = original_socket(static_cast<int>(state.wait_for(SYS_connect)));
    EXPECT_GE(connecting, 0);
    if (replace) {
      EXPECT_EQ(dup2(queued, connecting), connecting);
    }
    if (!cancel(opener)) {
      close(listener);
      close(queued);
      unlink(path.c_str());
      pthread_join(opener, nullptr);
      return;
    }
    if (replace) {
      EXPECT_EQ(fcntl(connecting, F_GETFD), 0);
      EXPECT_EQ(close(connecting), 0);
    } else {
      EXPECT_EQ(fcntl(connecting, F_GETFD), -1);
      EXPECT_EQ(errno, EBADF);
    }
  }
  const int first = accept4(listener, nullptr, nullptr, SOCK_CLOEXEC);
  ASSERT_GE(first, 0);
  EXPECT_EQ(close(first), 0);
  EXPECT_EQ(close(queued), 0);

  // A blocked receive pins the old socket. Even a complete, valid reply
  // must not publish the connection if dup2 replaced it during that wait.
  {
    WorkerSyscall state;
    std::jthread worker([&] {
      state.attach();
      EXPECT_EQ(open_kfd(), -1);
      EXPECT_EQ(errno, EBADF);
    });
    const int peer = accept4(listener, nullptr, nullptr, SOCK_CLOEXEC);
    ASSERT_GE(peer, 0);
    rocjitsu::RpcHeader request{};
    ASSERT_TRUE(rocjitsu::rpc_recv_exact(peer, &request, sizeof(request)));
    rocjitsu::RpcHandshakeResponse response{};
    response.version = rocjitsu::kRpcProtocolVersion;
    request.payload_bytes = sizeof(response);
    ASSERT_TRUE(rocjitsu::rpc_send_exact(peer, &request, sizeof(request)));
    ASSERT_TRUE(rocjitsu::rpc_send_exact(peer, &response, sizeof(response) - 2));
    const int pin = static_cast<int>(state.wait_for(SYS_recvmsg));
    const int socket = original_socket(pin);
    ASSERT_GE(socket, 0);
    int unread = -1;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    do {
      ASSERT_EQ(ioctl(socket, FIONREAD, &unread), 0);
    } while (unread && std::chrono::steady_clock::now() < deadline);
    EXPECT_EQ(unread, 0);
    EXPECT_EQ(state.wait_for(SYS_recvmsg), pin);
    int app[2];
    ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, app), 0);
    EXPECT_EQ(dup2(app[0], socket), socket);
    EXPECT_EQ(write(app[1], "x", 1), 1);
    const auto *last = reinterpret_cast<const char *>(&response) + sizeof(response) - 2;
    EXPECT_TRUE(rocjitsu::rpc_send_exact(peer, last, 1));
    do {
      ASSERT_EQ(ioctl(pin, FIONREAD, &unread), 0);
    } while (unread && std::chrono::steady_clock::now() < deadline);
    EXPECT_TRUE(rocjitsu::rpc_send_exact(peer, last + 1, 1));
    worker.join();
    char ch{};
    EXPECT_EQ(recv(socket, &ch, 1, MSG_DONTWAIT), 1);
    EXPECT_EQ(ch, 'x');
    EXPECT_EQ(close(app[0]), 0);
    EXPECT_EQ(close(app[1]), 0);
    EXPECT_EQ(close(socket), 0);
    EXPECT_EQ(close(peer), 0);
  }

  enum class Wait {
    Handshake,
    ReplacedHandshake,
    Close,
    Reuse,
    ReplacedReuse,
    ClosedReuse,
    StreamReuse,
    PipeReuse
  };
  for (Wait wait : {Wait::Handshake, Wait::ReplacedHandshake, Wait::Close, Wait::Reuse,
                    Wait::ReplacedReuse, Wait::ClosedReuse, Wait::StreamReuse, Wait::PipeReuse}) {
    SCOPED_TRACE(static_cast<int>(wait));
    std::atomic<int> stale{-1};
    auto reuse = +[](void *arg) -> void * {
      const int kfd = open_kfd();
      const int alias = dup(kfd);
      EXPECT_EQ(close(kfd), 0);
      // Model libc bypassing all close hooks. The following open
      // has to retire the stale alias before returning its own file.
      EXPECT_EQ(syscall(SYS_close, alias), 0);
      static_cast<std::atomic<int> *>(arg)->store(alias);
      const int fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
      if (fd >= 0) {
        close(fd);
      }
      return nullptr;
    };
    const bool recycle = wait == Wait::Reuse || wait == Wait::ReplacedReuse ||
                         wait == Wait::ClosedReuse || wait == Wait::StreamReuse ||
                         wait == Wait::PipeReuse;
    WorkerSyscall state;
    void *arg = recycle ? static_cast<void *>(&stale) : &state;
    pthread_t worker;
    ASSERT_EQ(pthread_create(&worker, nullptr, recycle ? reuse : +client, arg), 0);
    pollfd ready{listener, POLLIN, 0};
    ASSERT_EQ(poll(&ready, 1, 5000), 1);
    const int peer = accept4(listener, nullptr, nullptr, SOCK_CLOEXEC);
    ASSERT_GE(peer, 0);
    const timeval timeout{5, 0};
    ASSERT_EQ(setsockopt(peer, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)), 0);
    rocjitsu::RpcHeader request{};
    ASSERT_TRUE(rocjitsu::rpc_recv_exact(peer, &request, sizeof(request)));
    ASSERT_EQ(request.opcode, rocjitsu::RPC_HANDSHAKE);
    if (wait == Wait::ReplacedHandshake) {
      stale.store(original_socket(static_cast<int>(state.wait_for(SYS_recvmsg))));
    }
    if (wait == Wait::Close || recycle) {
      rocjitsu::RpcHandshakeResponse response{};
      response.version = rocjitsu::kRpcProtocolVersion;
      request.payload_bytes = sizeof(response);
      ASSERT_TRUE(rocjitsu::rpc_send_exact(peer, &request, sizeof(request)));
      ASSERT_TRUE(rocjitsu::rpc_send_exact(peer, &response, sizeof(response)));
      ASSERT_TRUE(rocjitsu::rpc_recv_exact(peer, &request, sizeof(request)));
      ASSERT_EQ(request.opcode, rocjitsu::RPC_CLOSE);
    }
    const bool replaced = wait == Wait::ReplacedHandshake || wait == Wait::ReplacedReuse;
    std::vector<FILE *> streams;
    std::vector<int> pipes;
    if (wait == Wait::StreamReuse || wait == Wait::PipeReuse) {
      auto *previous = fdopen(stale.load(), "r");
      ASSERT_NE(previous, nullptr);
      ASSERT_EQ(fclose(previous), 0);
    }
    if (wait == Wait::PipeReuse) {
      // Neither fclose nor pipe2 publishes a new owner. Fill any lower
      // holes using pipes so the stale slot keeps its original stamp.
      int ends[2];
      do {
        ASSERT_EQ(pipe2(ends, O_CLOEXEC), 0);
        pipes.insert(pipes.end(), {ends[0], ends[1]});
      } while (ends[1] < stale.load());
      ASSERT_TRUE(ends[0] == stale.load() || ends[1] == stale.load());
    }
    if (wait == Wait::StreamReuse) {
      // Teardown may have left lower slots free. Reopen the same inode.
      do {
        auto *stream = fopen("/dev/null", "r");
        ASSERT_NE(stream, nullptr);
        streams.push_back(stream);
      } while (fileno(streams.back()) < stale.load());
      ASSERT_EQ(fileno(streams.back()), stale.load());
    }
    if (wait == Wait::ClosedReuse) {
      EXPECT_EQ(close(stale.load()), 0);
      EXPECT_EQ(fcntl(stale.load(), F_GETFD), -1);
      EXPECT_EQ(errno, EBADF);
      // Bypass publication and skip any lower slots freed by teardown.
      // Only close can have disarmed the old cancellation cleanup.
      EXPECT_EQ(syscall(SYS_fcntl, listener, F_DUPFD, stale.load()), stale.load());
    }
    if (replaced) {
      EXPECT_GE(stale.load(), 0);
      EXPECT_EQ(dup2(listener, stale.load()), stale.load());
    }
    if (!cancel(worker)) {
      shutdown(peer, SHUT_RDWR);
      ASSERT_EQ(pthread_join(worker, nullptr), 0);
    }
    for (FILE *stream : streams) {
      EXPECT_EQ(fclose(stream), 0);
    }
    for (int fd : pipes) {
      EXPECT_EQ(fcntl(fd, F_GETFD), FD_CLOEXEC);
      EXPECT_EQ(close(fd), 0);
    }
    if (wait == Wait::Reuse) {
      EXPECT_GE(stale.load(), 0);
      EXPECT_EQ(fcntl(stale.load(), F_GETFD), -1);
      EXPECT_EQ(errno, EBADF);
    } else if (replaced || wait == Wait::ClosedReuse) {
      EXPECT_EQ(fcntl(stale.load(), F_GETFD), 0);
      EXPECT_EQ(close(stale.load()), 0);
    }
    char byte;
    EXPECT_EQ(recv(peer, &byte, 1, 0), 0);
    EXPECT_EQ(close(peer), 0);
  }
  check_daemon_retirement(listener);
  EXPECT_EQ(unlink(path.c_str()), 0);
  EXPECT_EQ(close(listener), 0);
  const int local = open_kfd();
  ASSERT_GE(local, 0);
  EXPECT_TRUE(kfd_version_ok(local));
  EXPECT_EQ(close(local), 0);
}

namespace {

// Keep the receive window full so Linux frees the sender's slot but its
// final close waits for the peer. Closing the peer ends the wait early.
struct LingeringSocket {
  int sender = -1;
  int peer = -1;
  int watch = -1;

  ~LingeringSocket() {
    if (watch >= 0) {
      close(watch);
    }
  }

  void connect_and_fill(int stale_kfd = -1) {
    const int listener = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    ASSERT_GE(listener, 0);
    const int size = 4096;
    ASSERT_EQ(setsockopt(listener, SOL_SOCKET, SO_RCVBUF, &size, sizeof(size)), 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t length = sizeof(addr);
    ASSERT_EQ(bind(listener, reinterpret_cast<sockaddr *>(&addr), length), 0);
    ASSERT_EQ(listen(listener, 1), 0);
    ASSERT_EQ(getsockname(listener, reinterpret_cast<sockaddr *>(&addr), &length), 0);
    int alias = -1;
    if (stale_kfd >= 0) {
      alias = dup(stale_kfd);
      ASSERT_GE(alias, 0);
      ASSERT_EQ(syscall(SYS_close, alias), 0);
    }
    sender = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (alias >= 0) {
      ASSERT_EQ(sender, alias);
    }
    ASSERT_GE(sender, 0);
    ASSERT_EQ(setsockopt(sender, SOL_SOCKET, SO_SNDBUF, &size, sizeof(size)), 0);
    ASSERT_EQ(connect(sender, reinterpret_cast<sockaddr *>(&addr), length), 0);
    peer = accept4(listener, nullptr, nullptr, SOCK_CLOEXEC);
    ASSERT_GE(peer, 0);
    ASSERT_EQ(close(listener), 0);
    const linger option{1, 10};
    ASSERT_EQ(setsockopt(sender, SOL_SOCKET, SO_LINGER, &option, sizeof(option)), 0);
    std::array<char, 4096> bytes{};
    while (send(sender, bytes.data(), bytes.size(), MSG_DONTWAIT | MSG_NOSIGNAL) > 0) {
    }
    ASSERT_EQ(errno, EAGAIN);
    watch = inotify_init1(IN_CLOEXEC | IN_NONBLOCK);
    ASSERT_GE(watch, 0);
    const std::string path = "/proc/self/fd/" + std::to_string(sender);
    ASSERT_GE(inotify_add_watch(watch, path.c_str(), IN_CLOSE), 0);
  }

  // Linux sends IN_CLOSE before the socket release lingers. Polling the
  // sender with fstat can take the last file reference and move the linger
  // onto the observing thread.
  bool detached() const {
    pollfd ready{watch, POLLIN, 0};
    inotify_event event{};
    return poll(&ready, 1, 5000) == 1 && read(watch, &event, sizeof(event)) == sizeof(event) &&
           (event.mask & IN_CLOSE);
  }
};

} // namespace

TEST(InterposerDupTest, LingeringReplacementAllowsIndependentKfdOpen) {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  for (const bool cloexec : {false, true}) {
    LingeringSocket sock;
    ASSERT_NO_FATAL_FAILURE(sock.connect_and_fill());
    std::atomic<bool> done{false};
    std::thread replacer([&] {
      const int result = cloexec ? dup3(kfd, sock.sender, O_CLOEXEC) : dup2(kfd, sock.sender);
      EXPECT_EQ(result, sock.sender);
      done.store(true);
    });
    EXPECT_TRUE(sock.detached());
    const int other = open_kfd();
    EXPECT_GE(other, 0);
    EXPECT_EQ(close(other), 0);
    EXPECT_TRUE(kfd_version_ok(sock.sender));
    EXPECT_EQ(fcntl(sock.sender, F_GETFD), cloexec ? FD_CLOEXEC : 0);
    EXPECT_FALSE(done.load());
    EXPECT_EQ(close(sock.peer), 0);
    replacer.join();
    EXPECT_EQ(close(sock.sender), 0);
  }
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, BlockingNativeReplacementAllowsIndependentKfdOpen) {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  struct sigaction action {
  }, previous{};
  action.sa_handler = +[](int) { pthread_exit(nullptr); };
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSYS, &action, &previous), 0);
  static volatile sig_atomic_t unrelated = -1;
  struct sigaction prior_close {};
  action.sa_handler = +[](int) {
    const int saved = errno;
    unrelated = close(unrelated);
    errno = saved;
  };
  ASSERT_EQ(sigaction(SIGUSR1, &action, &prior_close), 0);
  for (int signal : {0, SIGSYS, SIGUSR1}) {
    if (signal == SIGUSR1) {
      unrelated = open("/dev/null", O_RDONLY | O_CLOEXEC);
      ASSERT_GE(unrelated, 0);
    }
    LingeringSocket sock;
    ASSERT_NO_FATAL_FAILURE(sock.connect_and_fill());
    std::atomic<bool> done{false};
    std::jthread replacer([&] {
      // Suppress socket pinning so the native dup2 itself blocks, just as
      // it would on a regular file awaiting a userspace filesystem flush.
      rocjitsu::test::set_syscall_error(SYS_getsockopt, EPERM);
      EXPECT_EQ(dup2(kfd, sock.sender), sock.sender);
      done.store(true);
    });
    EXPECT_TRUE(sock.detached());
    // The kernel rejects this native request without reading its argument.
    EXPECT_EQ(ioctl(sock.peer, SYNC_IOC_MERGE, reinterpret_cast<void *>(1)), -1);
    EXPECT_EQ(errno, ENOTTY);
    const int other = open_kfd();
    EXPECT_GE(other, 0);
    EXPECT_EQ(close(other), 0);
    EXPECT_FALSE(done.load());
    WorkerSyscall state;
    std::jthread reader([&] {
      state.attach();
      EXPECT_TRUE(kfd_version_ok(sock.sender));
    });
    EXPECT_GE(state.wait_for(SYS_futex), 0);
    if (signal) {
      EXPECT_EQ(pthread_kill(replacer.native_handle(), signal), 0);
    }
    EXPECT_EQ(close(sock.peer), 0);
    replacer.join();
    EXPECT_EQ(done.load(), signal != SIGSYS);
    if (signal == SIGUSR1) {
      EXPECT_EQ(unrelated, 0);
    }
    reader.join();
    EXPECT_TRUE(kfd_version_ok(sock.sender));
    EXPECT_EQ(close(sock.sender), 0);
  }
  EXPECT_EQ(sigaction(SIGUSR1, &prior_close, nullptr), 0);
  EXPECT_EQ(sigaction(SIGSYS, &previous, nullptr), 0);
  EXPECT_EQ(close(kfd), 0);
}

#if defined(__x86_64__)
static int eventfd_id(int fd) {
  std::ifstream info("/proc/self/fdinfo/" + std::to_string(fd));
  for (std::string key; info >> key;) {
    int value;
    if (key == "eventfd-id:" && info >> value) {
      return value;
    }
  }
  return -1;
}
#endif

// Open the render node first. The simulator has an event, but has no
// public KFD alias yet. A trap can install a different event and
// exit before dup3 reports whether the old backing was displaced.
TEST(InterposerDupTest, ExitingPrivateRedirectChecksInstalledEvent) {
#if defined(__x86_64__)
  auto execution_fd =
      reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "rj_interposer_test_execution_fd"));
  ASSERT_NE(execution_fd, nullptr);
  static int render, target, source;
  render = open_drm_render();
  ASSERT_GE(render, 0);
  target = execution_fd();
  ASSERT_GE(target, 0);
  source = eventfd(0, EFD_CLOEXEC);
  ASSERT_GE(source, 0);
  const int original = eventfd_id(target);
  const int incoming = eventfd_id(source);
  ASSERT_GE(original, 0);
  ASSERT_GE(incoming, 0);
  ASSERT_NE(incoming, original);

  static volatile sig_atomic_t install, inspected;
  struct sigaction action {
  }, previous{};
  action.sa_handler = +[](int) {
    // The render route normally reports a character device. Its
    // native metadata is safe to inspect under the private locks.
    struct stat file {};
    inspected = fstat(render, &file) == 0 && S_ISREG(file.st_mode);
    if (install && syscall(SYS_dup2, source, target) != target) {
      inspected = 0;
    }
    pthread_exit(PTHREAD_CANCELED);
  };
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSYS, &action, &previous), 0);
  for (bool replace : {false, true}) {
    install = replace;
    inspected = 0;
    std::jthread([] {
      sock_filter trap[] = {
          BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
          BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_dup3, 0, 3),
          BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, args[0])),
          BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, static_cast<unsigned>(source), 0, 1),
          BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRAP),
          BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
      };
      sock_fprog program{static_cast<unsigned short>(std::size(trap)), trap};
      ASSERT_EQ(prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), 0);
      ASSERT_EQ(prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program), 0);
      dup3(source, target, O_CLOEXEC);
      FAIL() << "Trapped redirect returned";
    }).join();
    EXPECT_EQ(inspected, 1);
    EXPECT_EQ(eventfd_id(target), replace ? incoming : original);
    EXPECT_EQ(execution_fd(), replace ? -1 : target);
  }
  EXPECT_EQ(sigaction(SIGSYS, &previous, nullptr), 0);
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  EXPECT_TRUE(kfd_version_ok(kfd));
  EXPECT_GE(eventfd_id(kfd), 0);
  EXPECT_NE(eventfd_id(kfd), incoming);
  const int copy = dup(target);
  ASSERT_GE(copy, 0);
  EXPECT_EQ(eventfd_id(copy), incoming);
  for (int fd : {copy, kfd, target, source, render}) {
    EXPECT_EQ(close(fd), 0);
  }
#else
  GTEST_SKIP() << "Trap uses x86-64 syscall numbers";
#endif
}

// Let the caller handle a synchronous trap and return an ordinary errno.
// Install the filter on a short-lived thread and trap only this mapping size.
TEST(InterposerDupTest, HandledSeccompTrapsReachCaller) {
#if defined(__x86_64__)
  struct sigaction action {
  }, previous{};
  static volatile sig_atomic_t backing = 0;
  static volatile sig_atomic_t snapshot_error = 0;
  static volatile sig_atomic_t last_kfd = -1;
  static volatile sig_atomic_t other = -1;
  static volatile sig_atomic_t held = -1;
  static volatile sig_atomic_t trap_tid = 0;
  static volatile sig_atomic_t opened = -1;
  action.sa_sigaction = +[](int, siginfo_t *info, void *context) {
    trap_tid = static_cast<sig_atomic_t>(syscall(SYS_gettid));
    if (info->si_syscall == SYS_dup2 || info->si_syscall == SYS_dup3) {
      const int target = held;
      auto busy = [](int result) { return result == -1 && errno == EBUSY; };
      int bytes = 0;
      held = busy(dup(target)) && busy(fcntl(target, F_DUPFD, 3)) &&
                     busy(fcntl(target, F_DUPFD_CLOEXEC, 3)) &&
                     busy(ioctl(target, FIONREAD, &bytes))
                 ? EBUSY
                 : 0;
    }
    if (info->si_syscall == SYS_dup3 && !backing) {
      // Linux can allocate the interrupted redirect's vacant target.
      opened = open("/dev/null", O_RDONLY | O_CLOEXEC);
      other = close(other);
    }
    if (info->si_syscall == SYS_mmap && held >= 0) {
      held = close(held) == -1 ? errno : 0;
      last_kfd = close(last_kfd) == -1 ? errno : 0;
      const int maps = open("/proc/self/maps", O_RDONLY);
      snapshot_error = maps < 0 ? errno : 0;
      if (maps >= 0) {
        close(maps);
      }
    }
    static_cast<ucontext_t *>(context)->uc_mcontext.gregs[REG_RAX] = -EREMOTEIO;
  };
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSYS, &action, &previous), 0);
  const int input = dup(STDIN_FILENO);
  ASSERT_GE(input, 0);
  std::jthread([] {
    constexpr size_t length = 4137;
    const int source = make_sized_memfd(length);
    ASSERT_GE(source, 0);
    const int target = dup(source);
    ASSERT_GE(target, 0);
    sock_filter trap[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
        // Older kernels also use dup3 inside the eventfd identity probe.
        // Trap only redirects from the application file.
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_dup2, 1, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_dup3, 0, 2),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, args[0])),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, static_cast<unsigned>(source), 5, 6),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_mremap, 2, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_munmap, 1, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_mmap, 0, 3),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, args[1])),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, length, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRAP),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    sock_fprog program{static_cast<unsigned short>(std::size(trap)), trap};
    ASSERT_EQ(prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), 0);
    ASSERT_EQ(prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program), 0);
    held = target;
    EXPECT_EQ(dup2(source, target), -1);
    EXPECT_EQ(errno, EREMOTEIO);
    EXPECT_EQ(held, EBUSY);
    held = -1;
    other = open("/dev/null", O_RDONLY | O_CLOEXEC);
    ASSERT_GE(other, 0);
    EXPECT_EQ(close(target), 0);
    held = target;
    EXPECT_EQ(dup3(source, target, O_CLOEXEC), -1);
    EXPECT_EQ(errno, EREMOTEIO);
    EXPECT_EQ(held, EBUSY);
    held = -1;
    EXPECT_EQ(other, 0);
    EXPECT_EQ(opened, target);
    EXPECT_EQ(fcntl(opened, F_GETFD), FD_CLOEXEC);
    EXPECT_EQ(close(opened), 0);
    EXPECT_EQ(mmap(nullptr, length, PROT_READ, MAP_PRIVATE, source, 0), MAP_FAILED);
    EXPECT_EQ(errno, EREMOTEIO);
    const int kfd = open_kfd();
    ASSERT_GE(kfd, 0);
    // The private eventfd reference is a relocatable target too.
    // Identify it independently of F_DUPFD_QUERY and the fd limit.
    const int event = eventfd_id(kfd);
    ASSERT_GE(event, 0);
    int anchor = -1;
    DIR *fds = opendir("/proc/self/fd");
    ASSERT_NE(fds, nullptr);
    while (auto *entry = readdir(fds)) {
      if (int fd = std::atoi(entry->d_name); fd != kfd && fd > anchor && eventfd_id(fd) == event) {
        anchor = fd;
      }
    }
    closedir(fds);
    ASSERT_GE(anchor, 0);
    backing = 1;
    for (bool cloexec : {false, true}) {
      held = anchor;
      EXPECT_EQ(cloexec ? dup3(source, anchor, O_CLOEXEC) : dup2(source, anchor), -1);
      EXPECT_EQ(errno, EREMOTEIO);
      EXPECT_EQ(held, EBUSY);
      held = -1;
      EXPECT_EQ(eventfd_id(anchor), event);
      EXPECT_TRUE(kfd_version_ok(kfd));
    }
    backing = 0;
    // Distinct eventfds can share an inode. Policy may reject an
    // optional open-file comparison while allowing the redirect.
    const int counter = eventfd(0, EFD_CLOEXEC);
    ASSERT_GE(counter, 0);
    auto trap_command = [](int fd, unsigned command) {
      sock_filter filter[] = {
          BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
          BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_fcntl, 0, 5),
          BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, args[0])),
          BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, static_cast<unsigned>(fd), 0, 3),
          BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, args[1])),
          BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, command, 0, 1),
          BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRAP),
          BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
      };
      sock_fprog comparison{static_cast<unsigned short>(std::size(filter)), filter};
      ASSERT_EQ(prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &comparison), 0);
    };
    std::jthread([&] {
      ASSERT_NO_FATAL_FAILURE(trap_command(anchor, 1027 /* F_DUPFD_QUERY */));
      EXPECT_EQ(syscall(SYS_fcntl, anchor, 1027, counter), -1);
      EXPECT_EQ(errno, EREMOTEIO);
      EXPECT_EQ(dup2(counter, anchor), anchor);
    }).join();
    EXPECT_NE(eventfd_id(counter), event);
    EXPECT_EQ(eventfd_id(anchor), eventfd_id(counter));
    EXPECT_TRUE(kfd_version_ok(kfd));
    EXPECT_EQ(close(anchor), 0);
    EXPECT_EQ(close(counter), 0);
    void *space = mmap(nullptr, 8192, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(space, MAP_FAILED);
    auto fixed = [&] {
      trap_tid = 0;
      EXPECT_EQ(mmap(space, length, PROT_READ, MAP_PRIVATE | MAP_FIXED, source, 0), MAP_FAILED);
      EXPECT_EQ(errno, EREMOTEIO);
      EXPECT_EQ(trap_tid, syscall(SYS_gettid));
    };
    fixed();
    EXPECT_EQ(mremap(space, length, 4096, 0), MAP_FAILED);
    EXPECT_EQ(errno, EREMOTEIO);
    EXPECT_EQ(munmap(space, length), -1);
    EXPECT_EQ(errno, EREMOTEIO);
    // Exhaust only this thread's pin operation. A process-wide limit
    // would prevent sanitizer and GPU threads from opening their files.
    ASSERT_NO_FATAL_FAILURE(rocjitsu::test::set_syscall_error(SYS_fcntl, EMFILE, F_DUPFD_CLOEXEC));
    const int marker = memfd_create("rocjitsu_remote_kfd", MFD_CLOEXEC);
    ASSERT_GE(marker, 0);
    ASSERT_EQ(ftruncate(marker, 4096), 0);
    void *view = mmap(nullptr, 4096, PROT_READ, MAP_PRIVATE, marker, 0);
    ASSERT_NE(view, MAP_FAILED);
    std::jthread([&] {
      ASSERT_NO_FATAL_FAILURE(trap_command(source, F_GETFD));
      EXPECT_EQ(syscall(SYS_fcntl, source, F_GETFD), -1);
      EXPECT_EQ(errno, EREMOTEIO);
      EXPECT_EQ(mmap(space, 4096, PROT_READ, MAP_PRIVATE | MAP_FIXED, source, 0), space);
      held = source;
      // Retiring the last connection here would wait on the
      // interrupted mapping's RPC mutex.
      last_kfd = kfd;
      fixed();
      EXPECT_EQ(last_kfd, EBUSY);
      EXPECT_TRUE(kfd_version_ok(kfd));
      EXPECT_EQ(held, EBUSY);
      EXPECT_EQ(snapshot_error, EBUSY);
      held = -1;
      const int snapshot = open("/proc/self/maps", O_RDONLY);
      ASSERT_GE(snapshot, 0);
      EXPECT_EQ(close(snapshot), 0);
    }).join();
    EXPECT_EQ(munmap(view, 4096), 0);
    EXPECT_EQ(close(marker), 0);
    EXPECT_EQ(munmap(space, 8192), 0);
    // A returning close trap leaves the GPU file installed. Restrict
    // just the closer so this thread can still close it normally.
    std::jthread([kfd] {
      sock_filter filter[] = {
          BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
          BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_close, 0, 3),
          BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, args[0])),
          BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, static_cast<unsigned>(kfd), 0, 1),
          BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRAP),
          BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
      };
      sock_fprog reject_close{static_cast<unsigned short>(std::size(filter)), filter};
      ASSERT_EQ(prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &reject_close), 0);
      EXPECT_EQ(close(kfd), -1);
      EXPECT_EQ(errno, EREMOTEIO);
    }).join();
    EXPECT_TRUE(kfd_version_ok(kfd));
    EXPECT_EQ(close(kfd), 0);
    EXPECT_EQ(close(source), 0);

    // Both stream and numeric close must work when policy traps F_GETFD.
    // Verify the handler first, then close with the same policy active.
    FILE *file = fopen("/dev/null", "r");
    ASSERT_NE(file, nullptr);
    const int fd = fileno(file);
    ASSERT_GE(fd, 3);
    const int numeric = open("/dev/null", O_RDONLY);
    ASSERT_GE(numeric, 0);
    FILE *standard = fdopen(STDIN_FILENO, "r");
    ASSERT_NE(standard, nullptr);
    sock_filter getfd[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_fcntl, 0, 7),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, args[0])),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, STDIN_FILENO, 2, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, static_cast<unsigned>(fd), 1, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, static_cast<unsigned>(numeric), 0, 3),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, args[1])),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, F_GETFD, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRAP),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    sock_fprog close_filter{static_cast<unsigned short>(std::size(getfd)), getfd};
    ASSERT_EQ(prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &close_filter), 0);
    EXPECT_EQ(syscall(SYS_fcntl, fd, F_GETFD), -1);
    EXPECT_EQ(errno, EREMOTEIO);
    EXPECT_EQ(fclose(file), 0);
    // Internal vacancy probes during protected operations must
    // not trap a command the application did not issue.
    EXPECT_EQ(dup2(STDIN_FILENO, numeric), numeric);
    EXPECT_EQ(dup3(STDIN_FILENO, numeric, O_CLOEXEC), numeric);
    const int maps = open("/proc/self/maps", O_RDONLY);
    EXPECT_GE(maps, 0);
    if (maps >= 0) {
      EXPECT_EQ(close(maps), 0);
    }
    EXPECT_EQ(close(numeric), 0);
    EXPECT_EQ(fclose(standard), 0);
  }).join();
  EXPECT_EQ(dup2(input, STDIN_FILENO), STDIN_FILENO);
  EXPECT_EQ(close(input), 0);
  EXPECT_EQ(sigaction(SIGSYS, &previous, nullptr), 0);
#else
  GTEST_SKIP() << "Requires the x86-64 signal context";
#endif
}

TEST(InterposerDupTest, StaleKfdEntryDoesNotSerializeSocketLinger) {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  const int render = open_drm_render();
  ASSERT_GE(render, 0);
  drm_syncobj_create create{};
  create.flags = DRM_SYNCOBJ_CREATE_SIGNALED;
  ASSERT_EQ(ioctl(render, DRM_IOCTL_SYNCOBJ_CREATE, &create), 0);
  drm_syncobj_handle fence{};
  fence.handle = create.handle;
  fence.flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE;
  ASSERT_EQ(ioctl(render, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &fence), 0);
  drm_amdgpu_gem_create bo{};
  bo.in.bo_size = 4096;
  bo.in.domains = AMDGPU_GEM_DOMAIN_CPU;
  ASSERT_EQ(ioctl(render, DRM_IOCTL_AMDGPU_GEM_CREATE, &bo), 0);
  drm_prime_handle prime{};
  prime.handle = bo.out.handle;
  ASSERT_EQ(ioctl(render, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime), 0);
  for (int old : {kfd, render, fence.fd, prime.fd}) {
    LingeringSocket sock;
    ASSERT_NO_FATAL_FAILURE(sock.connect_and_fill(old));
    std::atomic<bool> done{false};
    std::jthread closer([&] {
      EXPECT_EQ(close(sock.sender), 0);
      done.store(true);
    });
    EXPECT_TRUE(sock.detached());
    const int other = open_kfd();
    EXPECT_GE(other, 0);
    EXPECT_TRUE(kfd_version_ok(other));
    EXPECT_FALSE(done.load());
    EXPECT_EQ(close(sock.peer), 0);
    closer.join();
    EXPECT_EQ(close(other), 0);
  }
  EXPECT_EQ(close(prime.fd), 0);
  EXPECT_EQ(close(fence.fd), 0);
  EXPECT_EQ(close(render), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, OrdinaryOpenCanReuseLingeringSlot) {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  enum class Reuse { Memfd, Open, Pipe, PipeDup };
  for (Reuse reuse : {Reuse::Memfd, Reuse::Open, Reuse::Pipe, Reuse::PipeDup}) {
    LingeringSocket sock;
    ASSERT_NO_FATAL_FAILURE(sock.connect_and_fill());
    std::atomic<bool> done{false};
    std::jthread closer([&] {
      // With no cookie this also exercises slot reuse during an ordinary
      // file's slow flush. Keep the other case independent of open().
      if (reuse != Reuse::Memfd) {
        rocjitsu::test::set_syscall_error(SYS_getsockopt, EPERM);
      }
      EXPECT_EQ(close(sock.sender), 0);
      done.store(true);
    });
    EXPECT_TRUE(sock.detached());
    int ends[2]{-1, -1};
    if (reuse == Reuse::Pipe || reuse == Reuse::PipeDup) {
      ASSERT_EQ(pipe2(ends, O_CLOEXEC), 0);
    }
    const int reused = reuse == Reuse::Open    ? open("/dev/null", O_RDONLY | O_CLOEXEC)
                       : reuse == Reuse::Memfd ? memfd_create("reused-slot", MFD_CLOEXEC)
                                               : ends[0];
    EXPECT_EQ(reused, sock.sender);
    if (reuse == Reuse::Open || reuse == Reuse::PipeDup) {
      EXPECT_EQ(dup2(kfd, reused), reused);
      EXPECT_TRUE(kfd_version_ok(reused));
    }
    EXPECT_EQ(close(reused), 0);
    if (ends[1] >= 0) {
      EXPECT_EQ(close(ends[1]), 0);
    }
    EXPECT_FALSE(done.load());
    EXPECT_EQ(close(sock.peer), 0);
  }
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, CancelledLingeringCloseReleasesItsSlot) {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  LingeringSocket sock;
  ASSERT_NO_FATAL_FAILURE(sock.connect_and_fill());
  pthread_t closer;
  ASSERT_EQ(pthread_create(
                &closer, nullptr,
                [](void *arg) -> void * {
                  close(*static_cast<int *>(arg));
                  return nullptr;
                },
                &sock.sender),
            0);
  EXPECT_TRUE(sock.detached());
  EXPECT_EQ(pthread_cancel(closer), 0);
  void *result = nullptr;
  // Cancellation must interrupt the blocked close without peer progress.
  timespec deadline{};
  clock_gettime(CLOCK_REALTIME, &deadline);
  deadline.tv_sec += 5;
  const int joined = pthread_timedjoin_np(closer, &result, &deadline);
  EXPECT_EQ(joined, 0);
  EXPECT_EQ(close(sock.peer), 0);
  if (joined != 0) {
    EXPECT_EQ(pthread_join(closer, &result), 0);
  }
  EXPECT_EQ(result, PTHREAD_CANCELED);
  ASSERT_EQ(dup2(kfd, sock.sender), sock.sender);
  EXPECT_TRUE(kfd_version_ok(sock.sender));
  EXPECT_EQ(close(sock.sender), 0);
  EXPECT_EQ(close(kfd), 0);
}

using FdHook = void (*)(void (*)(int, void *), void *);

struct ReuseSlot {
  FdHook hook;
  int slot;
  int (*open_file)();
  static void replace(int, void *arg) {
    const auto &reuse = *static_cast<ReuseSlot *>(arg);
    auto *stream = fdopen(reuse.slot, "r");
    ASSERT_NE(stream, nullptr);
    ASSERT_EQ(fclose(stream), 0);
    EXPECT_EQ(reuse.open_file(), reuse.slot);
  }
  void arm(bool after_swap) {
    if (after_swap) {
      hook([](int, void *arg) { static_cast<ReuseSlot *>(arg)->hook(replace, arg); }, this);
    } else {
      hook(replace, this);
    }
  }
};

// The source becomes available to private aliases when dup2 returns,
// before the redirect is published. Only the owning mapper can wait
// for that publication when closing the new alias.
static void check_fixed_mapping_exit(int file) {
  using Hold = void (*)(void (*)(void *), void *);
  auto hold = reinterpret_cast<Hold>(dlsym(RTLD_DEFAULT, "rj_interposer_test_hold_mappings"));
  ASSERT_NE(hold, nullptr);
  struct sigaction action {
  }, previous{};
  action.sa_handler = +[](int) { pthread_exit(nullptr); };
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSYS, &action, &previous), 0);
  enum class Change { Anonymous, File, Remap };
  for (auto change : {Change::Anonymous, Change::File, Change::Remap}) {
    constexpr size_t size = 4096;
    auto *base =
        static_cast<char *>(mmap(nullptr, 3 * size, PROT_READ, MAP_ANONYMOUS | MAP_SHARED, -1, 0));
    ASSERT_NE(base, MAP_FAILED);
    char *page = base + 2 * size;
    WorkerSyscall state;
    std::barrier gate(2);
    std::atomic<bool> entered{false};
    std::jthread mapper([&] {
      state.attach();
      gate.arrive_and_wait();
      entered.store(true);
      if (change == Change::Remap) {
        // Clone keeps the source mapped. Pick a page that cannot
        // require a huge-page recheck.
        char *source = reinterpret_cast<uintptr_t>(base) % (2U << 20) ? base : base + size;
        (void)mremap(source, 0, size, MREMAP_MAYMOVE | MREMAP_FIXED, page);
      } else {
        const int fd = change == Change::File ? file : -1;
        (void)mmap(page, size, PROT_READ, MAP_FIXED | MAP_PRIVATE | (fd < 0 ? MAP_ANONYMOUS : 0),
                   fd, 0);
      }
      ADD_FAILURE() << "mapper returned after signal";
    });
    auto interrupt = [&] {
      gate.arrive_and_wait();
      while (!entered.load()) {
        std::this_thread::yield();
      }
      EXPECT_NE(state.wait_for(SYS_futex), -1);
      EXPECT_EQ(pthread_kill(mapper.native_handle(), SIGSYS), 0);
    };
    hold([](void *arg) { (*static_cast<decltype(interrupt) *>(arg))(); }, &interrupt);
    mapper.join();
    // The installed view and both driver locks must be usable by the parent.
    EXPECT_EQ(mprotect(page, 4096, PROT_READ | PROT_WRITE), 0);
    EXPECT_EQ(munmap(base, 3 * size), 0);
  }
  EXPECT_EQ(sigaction(SIGSYS, &previous, nullptr), 0);
}

static void check_mapping_reuses_source() {
  auto hook = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  auto borrow = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_borrowed"));
  auto refs =
      reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "rj_interposer_test_local_ref_count"));
  ASSERT_NE(hook, nullptr);
  ASSERT_NE(borrow, nullptr);
  ASSERT_NE(refs, nullptr);
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  const int baseline = refs();
  const int target = make_sized_memfd(4096);
  ASSERT_GE(target, 3);
  const int source = dup(target);
  ASSERT_GT(source, target);
  std::barrier swapped(2), mapped(2);
  auto after = [&] {
    hook(
        [](int, void *arg) {
          auto &gate = *static_cast<std::barrier<> *>(arg);
          gate.arrive_and_wait();
          gate.arrive_and_wait();
        },
        &swapped);
  };
  std::jthread redirect([&] {
    hook([](int, void *arg) { (*static_cast<decltype(after) *>(arg))(); }, &after);
    EXPECT_EQ(dup2(source, target), target);
  });
  swapped.arrive_and_wait();
  EXPECT_EQ(syscall(SYS_close, source), 0);
  std::promise<void> done;
  auto finished = done.get_future();
  int alias = -1;
  auto hold = [&](int fd) {
    alias = fd;
    mapped.arrive_and_wait();
    mapped.arrive_and_wait();
  };
  std::jthread mapper([&] {
    borrow([](int fd, void *arg) { (*static_cast<decltype(hold) *>(arg))(fd); }, &hold);
    // Even a rejected KFD offset acquires and must retire its route.
    void *view = mmap(nullptr, 4096, PROT_READ, MAP_SHARED, kfd, 0);
    if (view != MAP_FAILED) {
      munmap(view, 4096);
    }
    done.set_value();
  });
  mapped.arrive_and_wait();
  EXPECT_EQ(alias, source);
  EXPECT_EQ(refs(), baseline + 1);
  EXPECT_EQ(close(alias), -1);
  EXPECT_EQ(errno, EBUSY);
  mapped.arrive_and_wait();
  EXPECT_EQ(finished.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  swapped.arrive_and_wait();
  redirect.join();
  mapper.join();
  EXPECT_EQ(refs(), baseline);

  check_fixed_mapping_exit(target);

  // Exit after the kernel installed KFD but before the interposer
  // reacquires lifecycle. The published target must retain its route.
  std::jthread installed([&] {
    hook(
        [](int, void *arg) {
          (*static_cast<FdHook *>(arg))([](int, void *) { pthread_exit(nullptr); }, nullptr);
        },
        &hook);
    (void)dup2(kfd, target);
    ADD_FAILURE() << "redirect did not exit after the swap";
  });
  installed.join();
  EXPECT_EQ(refs(), baseline + 1);
  EXPECT_TRUE(kfd_version_ok(target));
  EXPECT_EQ(close(target), 0);
  EXPECT_EQ(refs(), baseline);
  EXPECT_EQ(close(kfd), 0);
  EXPECT_EQ(refs(), baseline - 1);
}

// Install a chain before any allocating caller knows its return value.
// A middle caller can finish after losing both its source and result.
TEST(InterposerDupTest, FreshDuplicatesPublishInAnyOrder) {
  const auto hook = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  ASSERT_NE(hook, nullptr);
  const int primary = open_kfd();
  ASSERT_GE(primary, 0);
  for (bool close_first : {false, true}) {
    std::array order{0, 1, 2};
    do {
      struct Stage {
        int fd = -1;
        std::barrier<> gate{2};
        std::jthread worker;
      } stages[3];
      int input = primary;
      for (auto &stage : stages) {
        stage.worker = std::jthread([&, input] {
          auto installed = [&](int fd) {
            stage.fd = fd;
            stage.gate.arrive_and_wait();
            stage.gate.arrive_and_wait();
          };
          auto arm = [&] {
            hook([](int fd, void *arg) { (*static_cast<decltype(installed) *>(arg))(fd); },
                 &installed);
          };
          if (input == primary) {
            arm();
          } else {
            hook([](int, void *arg) { (*static_cast<decltype(arm) *>(arg))(); }, &arm);
          }
          const int fd = dup(input);
          if (stage.fd < 0) {
            hook(nullptr, nullptr);
            ADD_FAILURE() << "missed duplicate installation";
            installed(fd);
          }
          EXPECT_EQ(stage.fd, fd);
        });
        stage.gate.arrive_and_wait();
        input = stage.fd;
        EXPECT_GE(input, 0);
      }
      for (int index : {1, 0}) {
        if (index == 0 && !close_first) {
          continue;
        }
        FILE *stream = fdopen(stages[index].fd, "r");
        EXPECT_NE(stream, nullptr);
        if (stream) {
          EXPECT_EQ(fclose(stream), 0);
        }
      }
      for (int index : order) {
        stages[index].gate.arrive_and_wait();
        stages[index].worker.join();
      }
      EXPECT_TRUE(kfd_version_ok(input));
      EXPECT_EQ(close(input), 0);
      if (!close_first) {
        EXPECT_TRUE(kfd_version_ok(stages[0].fd));
        EXPECT_EQ(close(stages[0].fd), 0);
      }
    } while (std::next_permutation(order.begin(), order.end()));
  }
  EXPECT_EQ(close(primary), 0);
}

TEST(InterposerDupTest, FixedDupTracksReusedSourceAndTarget) {
  check_mapping_reuses_source();
  const auto on_fd = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  ASSERT_NE(on_fd, nullptr);
  const int kfd = open_kfd(); // Finish private backing allocation before recycling public slots.
  ASSERT_GE(kfd, 0);
  {
    const int source = open_drm_render();
    const int target = open_drm_render();
    ASSERT_GE(source, 0);
    ASSERT_GE(target, 0);
    struct stat initial {};
    ASSERT_EQ(fstat(source, &initial), 0);
    ASSERT_TRUE(S_ISCHR(initial.st_mode));
    auto check = [&](int fd) {
      struct stat current {};
      ASSERT_EQ(fstat(fd, &current), 0);
      EXPECT_TRUE(S_ISCHR(current.st_mode));
      EXPECT_EQ(current.st_rdev, initial.st_rdev);
    };
    auto before = [&] {
      on_fd([](int fd, void *arg) { (*static_cast<decltype(check) *>(arg))(fd); }, &check);
    };
    on_fd([](int, void *arg) { (*static_cast<decltype(before) *>(arg))(); }, &before);
    EXPECT_EQ(dup2(source, target), target);
    const int fresh = open_drm_render();
    ASSERT_GE(fresh, 0);
    const auto on_stat =
        reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_stat"));
    ASSERT_NE(on_stat, nullptr);
    auto swap = [&](int slot) { EXPECT_EQ(dup2(fresh, slot), slot); };
    on_stat([](int fd, void *arg) { (*static_cast<decltype(swap) *>(arg))(fd); }, &swap);
    check(target);
    EXPECT_EQ(close(fresh), 0);
    int pair[2];
    ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, pair), 0);
    bool observed = false;
    auto pinned = [&](int slot) {
      observed = true;
      check(slot);
    };
    auto arm_check = [&] {
      on_fd([](int fd, void *arg) { (*static_cast<decltype(pinned) *>(arg))(fd); }, &pinned);
    };
    on_fd([](int, void *arg) { (*static_cast<decltype(arm_check) *>(arg))(); }, &arm_check);
    EXPECT_EQ(dup2(source, pair[0]), pair[0]);
    EXPECT_TRUE(observed);
    EXPECT_EQ(close(pair[0]), 0);
    EXPECT_EQ(close(pair[1]), 0);
    EXPECT_EQ(close(source), 0);
    check(target);
    EXPECT_EQ(close(target), 0);
  }

  {
    FILE *origin = fopen("/dev/null", "r");
    ASSERT_NE(origin, nullptr);
    const int source = fileno(origin);
    const int target = dup(source);
    ASSERT_GE(target, 0);
    FILE *old = fdopen(target, "r");
    ASSERT_NE(old, nullptr);
    std::barrier gate(2);
    std::jthread closer([&] {
      on_fd(
          [](int, void *p) {
            auto &wait = *static_cast<std::barrier<> *>(p);
            wait.arrive_and_wait();
            wait.arrive_and_wait();
          },
          &gate);
      EXPECT_EQ(fclose(old), 0);
    });
    // The ordinary file has detached but its stamp still exists.
    gate.arrive_and_wait();
    auto erase_stamp = [&] {
      gate.arrive_and_wait();
      closer.join();
    };
    auto installed = [&] {
      on_fd([](int, void *p) { (*static_cast<decltype(erase_stamp) *>(p))(); }, &erase_stamp);
    };
    auto replace = [&] {
      EXPECT_EQ(fclose(origin), 0);
      EXPECT_EQ(fcntl(kfd, F_DUPFD, source), source);
      on_fd([](int, void *p) { (*static_cast<decltype(installed) *>(p))(); }, &installed);
    };
    on_fd([](int, void *p) { (*static_cast<decltype(replace) *>(p))(); }, &replace);
    EXPECT_EQ(fcntl(source, F_DUPFD, target), target);
    if (closer.joinable()) {
      on_fd(nullptr, nullptr);
      erase_stamp();
      ADD_FAILURE() << "missed backend retain";
    }
    EXPECT_TRUE(kfd_version_ok(target));
    EXPECT_EQ(close(source), 0);
    EXPECT_EQ(close(target), 0);
  }

  enum class Order { RedirectFirst, AllocatorFirst, ReplacedSource, Render };
  for (auto order :
       {Order::RedirectFirst, Order::AllocatorFirst, Order::ReplacedSource, Order::Render}) {
    const bool close_before_publication = order != Order::RedirectFirst;
    FILE *origin = nullptr;
    if (order == Order::ReplacedSource) {
      origin = fopen("/dev/null", "r");
      ASSERT_NE(origin, nullptr);
    }
    const bool render = order == Order::Render;
    const int from = render ? open_drm_render() : origin ? fileno(origin) : kfd;
    ASSERT_GE(from, 0);
    FILE *stream = fopen("/dev/null", "r");
    ASSERT_NE(stream, nullptr);
    const int source = fileno(stream);
    const int target = render ? open_drm_render() : open("/dev/null", O_RDONLY);
    ASSERT_GE(target, 0);
    std::barrier gate(2);
    auto pause = +[](int, void *arg) {
      auto &barrier = *static_cast<std::barrier<> *>(arg);
      barrier.arrive_and_wait();
      barrier.arrive_and_wait();
    };
    std::jthread redirect([&] {
      auto before = [&] {
        if (close_before_publication) {
          on_fd(pause, &gate);
        }
        pause(source, &gate);
      };
      on_fd([](int, void *arg) { (*static_cast<decltype(before) *>(arg))(); }, &before);
      EXPECT_EQ(dup2(source, target), target);
    });
    gate.arrive_and_wait();
    EXPECT_EQ(fclose(stream), 0);

    // Linux installs the GPU alias. The fixed redirect copies it
    // before the allocating call can publish its returned number.
    const auto check_render = [&] {
      struct stat initial {
      }, current{};
      ASSERT_EQ(fstat(from, &initial), 0);
      ASSERT_EQ(fstat(target, &current), 0);
      EXPECT_TRUE(S_ISCHR(current.st_mode));
      EXPECT_EQ(current.st_rdev, initial.st_rdev);
    };
    bool resumed = false;
    auto installed = [&](int slot) {
      resumed = true;
      gate.arrive_and_wait();
      if (close_before_publication) {
        gate.arrive_and_wait();
        if (render) {
          check_render();
        }
        // Both calls are still pending. Remove the only evidence at
        // the source and let its allocator publish first.
        FILE *replacement = slot >= 0 ? fdopen(slot, "r") : nullptr;
        EXPECT_NE(replacement, nullptr);
        if (replacement) {
          EXPECT_EQ(fclose(replacement), 0);
        }
      } else {
        redirect.join();
      }
    };
    auto observe_install = [&] {
      on_fd([](int slot, void *arg) { (*static_cast<decltype(installed) *>(arg))(slot); },
            &installed);
    };
    auto replace_source = [&] {
      // The original reservation is empty. Only the live source
      // will identify the alias when its allocator finishes first.
      EXPECT_EQ(fclose(origin), 0);
      EXPECT_EQ(fcntl(kfd, F_DUPFD, from), from);
      observe_install();
    };
    if (origin) {
      on_fd([](int, void *arg) { (*static_cast<decltype(replace_source) *>(arg))(); },
            &replace_source);
    } else {
      observe_install();
    }
    const int fresh = fcntl(from, F_DUPFD, source);
    if (!resumed) {
      on_fd(nullptr, nullptr);
      installed(fresh);
      ADD_FAILURE() << "missed fresh duplicate installation";
    }
    if (close_before_publication) {
      gate.arrive_and_wait();
      redirect.join();
    }
    EXPECT_EQ(fresh, source);
    if (render) {
      check_render();
    } else {
      EXPECT_TRUE(kfd_version_ok(target));
    }
    EXPECT_EQ(close(target), 0);
    if (!close_before_publication) {
      EXPECT_EQ(close(fresh), 0);
    }
    if (order == Order::ReplacedSource || render) {
      EXPECT_EQ(close(from), 0);
    }
  }

  for (int recycle : {-1, 0, 1}) {
    const int source = recycle == 0 ? open("/dev/null", O_RDONLY) : dup(kfd);
    const int alias = open("/dev/null", O_RDONLY);
    ASSERT_GE(source, 0);
    ASSERT_GE(alias, 0);
    ReuseSlot reuse{on_fd, recycle < 0 ? -1 : recycle == 0 ? source : alias, open_kfd};
    std::jthread([&] {
      on_fd(
          [](int fd, void *arg) {
            const auto &slot = *static_cast<ReuseSlot *>(arg);
            if (slot.slot >= 0) {
              ReuseSlot::replace(fd, arg);
            }
            slot.hook(
                [](int, void *) {
                  rocjitsu::test::set_syscall_error(SYS_fcntl, EIO, 1027 /* F_DUPFD_QUERY */);
                },
                nullptr);
          },
          &reuse);
      EXPECT_EQ(dup2(source, alias), alias);
    }).join();
    EXPECT_TRUE(kfd_version_ok(alias));
    EXPECT_EQ(close(alias), 0);
    EXPECT_EQ(close(source), 0);
  }
  for (bool source_reused : {false, true}) {
    for (bool after : {false, true}) {
      SCOPED_TRACE(testing::Message() << "source " << source_reused << ", after " << after);
      const int source = open("/dev/null", O_RDONLY);
      const int target = open("/dev/null", O_RDONLY);
      ASSERT_GE(source, 0);
      ASSERT_GE(target, 0);
      ReuseSlot reuse{on_fd, source_reused ? source : target, open_kfd};
      reuse.arm(after);
      ASSERT_EQ(dup2(source, target), target);
      EXPECT_EQ(kfd_version_ok(source), source_reused);
      EXPECT_EQ(close(source), 0);
      // A pre-dup source open or a post-dup target open survives at the target.
      EXPECT_EQ(kfd_version_ok(target), source_reused ? !after : after);
      EXPECT_EQ(close(target), 0);
    }
  }
  // A render alias can take the target before the swap. Losing the
  // ordinary source afterward must not leave that displaced route live.
  const int source = open("/dev/null", O_RDONLY);
  const int target = dup(source);
  ASSERT_GE(target, 0);
  const int render = open_drm_render();
  ASSERT_GE(render, 0);
  struct Pair {
    FdHook hook;
    int render;
    int source;
  } pair{on_fd, render, source};
  on_fd(
      [](int fd, void *arg) {
        auto &pair = *static_cast<Pair *>(arg);
        auto *stream = fdopen(fd, "r");
        ASSERT_NE(stream, nullptr);
        EXPECT_EQ(fclose(stream), 0);
        EXPECT_EQ(dup(pair.render), fd);
        pair.hook(
            [](int, void *arg) {
              auto *stream = fdopen(static_cast<Pair *>(arg)->source, "r");
              ASSERT_NE(stream, nullptr);
              EXPECT_EQ(fclose(stream), 0);
            },
            arg);
      },
      &pair);
  ASSERT_EQ(dup2(source, target), target);
  drm_syncobj_create request{};
  EXPECT_EQ(ioctl(target, DRM_IOCTL_SYNCOBJ_CREATE, &request), -1);
  EXPECT_EQ(errno, ENOTTY);
  EXPECT_EQ(close(target), 0);
  EXPECT_EQ(close(render), 0);
  // The kernel can install a route that was neither the first nor the
  // last occupant of the source. Drop the keeper before checking it.
  const int recycled = open("/dev/null", O_RDONLY);
  const int copy = dup(recycled);
  ASSERT_GE(copy, 0);
  ReuseSlot intermediate{on_fd, recycled, open_kfd};
  on_fd(
      [](int fd, void *arg) {
        auto &r = *static_cast<ReuseSlot *>(arg);
        ReuseSlot::replace(fd, arg);
        r.open_file = [] { return open("/dev/null", O_RDONLY); };
        r.arm(false);
      },
      &intermediate);
  ASSERT_EQ(dup2(recycled, copy), copy);
  EXPECT_EQ(close(kfd), 0);
  EXPECT_TRUE(kfd_version_ok(copy));
  EXPECT_FALSE(kfd_version_ok(recycled));
  EXPECT_EQ(close(recycled), 0);
  EXPECT_EQ(close(copy), 0);
}

TEST(InterposerDupTest, FixedDupPreservesInstalledSyncFile) {
  const auto hook = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  ASSERT_NE(hook, nullptr);
  const int kfd = open_kfd();
  const int render = open_drm_render();
  ASSERT_GE(kfd, 0);
  ASSERT_GE(render, 0);
  drm_syncobj_create ready{};
  ready.flags = DRM_SYNCOBJ_CREATE_SIGNALED;
  ASSERT_EQ(ioctl(render, DRM_IOCTL_SYNCOBJ_CREATE, &ready), 0);
  // An ordinary open clears the old route without leaving a newer stamp.
  // Only a post-swap reuse should transfer the retained namespace or fence.
  drm_syncobj_handle exported{};
  exported.handle = ready.handle;
  exported.flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE;
  ASSERT_EQ(ioctl(render, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &exported), 0);
  drm_amdgpu_gem_create buffer{};
  buffer.in.bo_size = 4096;
  buffer.in.alignment = 65536;
  buffer.in.domains = AMDGPU_GEM_DOMAIN_CPU;
  ASSERT_EQ(ioctl(render, DRM_IOCTL_AMDGPU_GEM_CREATE, &buffer), 0);
  for (int from : {render, exported.fd}) {
    const int stale = dup(from);
    ASSERT_GE(stale, 0);
    auto *old = fdopen(stale, "r");
    ASSERT_NE(old, nullptr);
    ASSERT_EQ(fclose(old), 0);
    auto *stream = fopen("/dev/zero", "r");
    ASSERT_NE(stream, nullptr);
    ASSERT_EQ(fileno(stream), stale);
    const int alias = dup(stale);
    ASSERT_GE(alias, 0);
    for (int fd : {stale, alias}) {
      drm_version version{};
      EXPECT_EQ(ioctl(fd, DRM_IOCTL_VERSION, &version), -1);
      drm_syncobj_handle imported{};
      imported.handle = ready.handle;
      imported.fd = fd;
      imported.flags = DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE;
      EXPECT_EQ(ioctl(render, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &imported), -1);
    }
    EXPECT_EQ(fclose(stream), 0);
    EXPECT_EQ(close(alias), 0);
    // A post-swap PRIME export reuses a slot that still remembers the
    // old namespace or fence. Neither may follow the exported buffer.
    const int ordinary = open("/dev/null", O_RDONLY);
    const int reused = dup(from);
    ASSERT_GE(reused, 0);
    struct Export {
      FdHook hook;
      int render;
      uint32_t handle;
      static void publish(int fd, void *arg) {
        const auto &e = *static_cast<Export *>(arg);
        auto *stream = fdopen(fd, "r");
        ASSERT_NE(stream, nullptr);
        ASSERT_EQ(fclose(stream), 0);
        drm_prime_handle prime{};
        prime.handle = e.handle;
        prime.flags = DRM_CLOEXEC;
        ASSERT_EQ(ioctl(e.render, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime), 0);
        EXPECT_EQ(prime.fd, fd);
      }
    } reuse_buffer{hook, render, buffer.out.handle};
    hook([](int, void *arg) { static_cast<Export *>(arg)->hook(Export::publish, arg); },
         &reuse_buffer);
    ASSERT_EQ(dup2(ordinary, reused), reused);
    drm_prime_handle prime{};
    prime.fd = reused;
    EXPECT_EQ(ioctl(render, DRM_IOCTL_PRIME_FD_TO_HANDLE, &prime), 0);
    drm_syncobj_create create_on_buffer{};
    EXPECT_EQ(ioctl(reused, DRM_IOCTL_SYNCOBJ_CREATE, &create_on_buffer), -1);
    EXPECT_EQ(close(reused), 0);
    EXPECT_EQ(close(ordinary), 0);
    const auto locked = reinterpret_cast<void (*)(void (*)(int))>(
        dlsym(RTLD_DEFAULT, "rj_interposer_test_locked_dup"));
    ASSERT_NE(locked, nullptr);
    for (bool fixed : {false, true}) {
      const int source = dup(from);
      ASSERT_GE(source, 0);
      const int socket_fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
      ASSERT_GE(socket_fd, 0);
      locked([](int slot) {
        ASSERT_EQ(syscall(SYS_close, slot), 0);
        EXPECT_EQ(syscall(SYS_openat, AT_FDCWD, "/dev/zero", O_RDONLY), slot);
      });
      const int copy = fixed ? dup2(source, socket_fd) : dup(source);
      ASSERT_GE(copy, 0);
      drm_syncobj_create create{};
      EXPECT_EQ(ioctl(copy, DRM_IOCTL_SYNCOBJ_CREATE, &create), -1);
      drm_syncobj_handle imported{};
      imported.handle = ready.handle;
      imported.fd = copy;
      imported.flags = DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE;
      EXPECT_EQ(ioctl(render, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &imported), -1);
      EXPECT_EQ(close(source), 0);
      EXPECT_EQ(close(copy), 0);
      if (!fixed) {
        EXPECT_EQ(close(socket_fd), 0);
      }
    }
    for (bool after : {false, true}) {
      const int source = dup(from);
      const int target = open("/dev/null", O_RDONLY);
      ASSERT_GE(source, 0);
      ASSERT_GE(target, 0);
      ReuseSlot reuse{hook, source, [] { return open("/dev/zero", O_RDONLY); }};
      reuse.arm(after);
      ASSERT_EQ(dup2(source, target), target);
      if (from == render) {
        drm_syncobj_create create{};
        EXPECT_EQ(ioctl(target, DRM_IOCTL_SYNCOBJ_CREATE, &create), after ? 0 : -1);
      } else {
        drm_syncobj_handle imported{};
        imported.handle = ready.handle;
        imported.fd = target;
        imported.flags = DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE;
        EXPECT_EQ(ioctl(render, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &imported), after ? 0 : -1);
      }
      EXPECT_EQ(close(source), 0);
      EXPECT_EQ(close(target), 0);
    }
  }
  EXPECT_EQ(close(exported.fd), 0);
  auto check = [&] {
    for (bool source_reused : {true, false}) {
      SCOPED_TRACE(source_reused);
      drm_syncobj_handle sync{};
      sync.handle = ready.handle;
      sync.flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE;
      ASSERT_EQ(ioctl(render, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &sync), 0);
      const int source = source_reused ? sync.fd : eventfd(0, EFD_CLOEXEC);
      const int target = open("/dev/null", O_RDONLY);
      ASSERT_GE(source, 0);
      ASSERT_GE(target, 0);
      struct Reuse {
        FdHook hook;
        int sync;
        bool source;
        static void after_swap(int target, void *arg) {
          const auto &reuse = *static_cast<Reuse *>(arg);
          auto *stream = fdopen(reuse.source ? reuse.sync : target, "r");
          ASSERT_NE(stream, nullptr);
          ASSERT_EQ(fclose(stream), 0);
          if (reuse.source) {
            EXPECT_EQ(open_kfd(), reuse.sync);
          } else {
            sync_merge_data merge{};
            merge.fd2 = reuse.sync;
            ASSERT_EQ(ioctl(reuse.sync, SYNC_IOC_MERGE, &merge), 0);
            EXPECT_EQ(merge.fence, target);
          }
        }
      } reuse{hook, sync.fd, source_reused};
      hook([](int, void *arg) { static_cast<Reuse *>(arg)->hook(Reuse::after_swap, arg); }, &reuse);
      ASSERT_EQ(dup2(source, target), target);
      if (source_reused) {
        EXPECT_TRUE(kfd_version_ok(source));
      } else {
        EXPECT_EQ(close(sync.fd), 0);
      }
      EXPECT_EQ(close(source), 0);
      sync.fd = target;
      sync.flags = DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE;
      EXPECT_EQ(ioctl(render, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &sync), 0);
      EXPECT_EQ(close(target), 0);
    }
  };
  check();
  std::jthread legacy([&] {
    rocjitsu::test::set_syscall_error(SYS_fcntl, EINVAL, 1027 /* F_DUPFD_QUERY */);
    check();
  });
  legacy.join();
  EXPECT_EQ(close(render), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, SocketPinSkipsPendingTarget) {
  const auto on_fd = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  ASSERT_NE(on_fd, nullptr);
  const int source = open("/dev/null", O_RDONLY);
  ASSERT_GE(source, 0);
  struct Pin {
    FdHook hook;
    int source;
    int socket;
    static void replace(int fd, void *arg) {
      const auto &pin = *static_cast<Pin *>(arg);
      auto *stream = fdopen(fd, "r");
      ASSERT_NE(stream, nullptr);
      ASSERT_EQ(fclose(stream), 0);
      auto borrow = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_borrowed"));
      ASSERT_NE(borrow, nullptr);
      int alias = -1;
      borrow([](int slot, void *out) { *static_cast<int *>(out) = slot; }, &alias);
      // Try to steal the alias while the socket redirect has dropped lifecycle.
      auto steal = [&] {
        ASSERT_GE(alias, 0);
        EXPECT_NE(alias, fd);
        EXPECT_EQ(dup2(pin.source, alias), -1);
        EXPECT_EQ(errno, EBUSY);
      };
      pin.hook([](int, void *arg) { (*static_cast<decltype(steal) *>(arg))(); }, &steal);
      EXPECT_EQ(dup2(pin.source, pin.socket), pin.socket);
      EXPECT_EQ(fcntl(alias, F_GETFD), -1);
      EXPECT_EQ(errno, EBADF);
    }
  };
  for (bool after : {false, true}) {
    const int target = dup(source);
    ASSERT_GE(target, 0);
    int sockets[2];
    ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets), 0);
    Pin pin{on_fd, source, sockets[0]};
    if (after) {
      on_fd([](int, void *arg) { static_cast<Pin *>(arg)->hook(Pin::replace, arg); }, &pin);
    } else {
      on_fd(Pin::replace, &pin);
    }
    EXPECT_EQ(dup2(source, target), target);
    char byte;
    EXPECT_EQ(recv(sockets[1], &byte, 1, MSG_DONTWAIT), 0);
    if (after) {
      EXPECT_EQ(fcntl(target, F_GETFD), -1);
      EXPECT_EQ(errno, EBADF);
    } else {
      EXPECT_EQ(close(target), 0);
    }
    for (int fd : sockets) {
      EXPECT_EQ(close(fd), 0);
    }
  }
  EXPECT_EQ(close(source), 0);
}

// Model the interval after Linux detaches a file and before a FUSE
// flush lets close retire its marker. No FUSE mount or extra pin is needed.
TEST(InterposerDupTest, FopenOfSameInodeRetiresPendingClose) {
  const auto on_fd = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  ASSERT_NE(on_fd, nullptr);
  const int target = open("/dev/null", O_RDONLY);
  const int old = open("/dev/zero", O_RDONLY);
  ASSERT_GE(target, 0);
  ASSERT_GE(old, 0);
  struct Pause {
    FdHook on_fd;
    std::barrier<> gate{2};
  } pause{on_fd};
  std::jthread closer([&] {
    on_fd(
        [](int, void *arg) {
          // Re-arm the hook for the return from native close.
          static_cast<Pause *>(arg)->on_fd(
              [](int, void *ptr) {
                auto &gate = static_cast<Pause *>(ptr)->gate;
                gate.arrive_and_wait();
                gate.arrive_and_wait();
              },
              arg);
        },
        &pause);
    EXPECT_EQ(close(old), 0);
  });
  pause.gate.arrive_and_wait();
  FILE *stream = fopen("/dev/zero", "re");
  EXPECT_NE(stream, nullptr);
  if (stream) {
    EXPECT_EQ(fileno(stream), old);
    EXPECT_EQ(dup2(fileno(stream), target), target);
    EXPECT_EQ(fclose(stream), 0);
  }
  pause.gate.arrive_and_wait();
  closer.join();
  char byte = 1;
  EXPECT_EQ(read(target, &byte, 1), 1);
  EXPECT_EQ(byte, 0);
  EXPECT_EQ(close(target), 0);
}

static void check_fresh_child_startup() {
  const pid_t child = fork();
  if (!child) {
    const int kfd = open_kfd();
    _exit(kfd >= 0 && kfd_version_ok(kfd) && close(kfd) == 0 ? 0 : 1);
  }
  ASSERT_GT(child, 0);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

// The redirect is pending. Hold the registry until a competing
// close is interrupted in its check for a busy private owner.
static void check_exit_during_close_probe(int target) {
  using Acquire = int (*)(void (*)(int, void *), void *);
  auto acquire =
      reinterpret_cast<Acquire>(dlsym(RTLD_DEFAULT, "rj_interposer_test_private_acquisition"));
  ASSERT_NE(acquire, nullptr);
  WorkerSyscall state;
  std::atomic<bool> ready{false};
  std::atomic<bool> start{false};
  std::jthread closer([&] {
    state.attach();
    ready.store(true);
    while (!start.load()) {
      std::this_thread::yield();
    }
    (void)close(target);
    ADD_FAILURE() << "close returned";
  });
  while (!ready.load()) {
    std::this_thread::yield();
  }
  auto interrupt = [&] {
    start.store(true);
    EXPECT_NE(state.wait_for(SYS_futex), -1);
    EXPECT_EQ(pthread_kill(closer.native_handle(), SIGSYS), 0);
    closer.join();
  };
  EXPECT_GE(
      acquire([](int, void *arg) { (*static_cast<decltype(interrupt) *>(arg))(); }, &interrupt), 0);
  if (!start.load()) {
    interrupt();
  }
}

static void check_exit_during_swap(bool fresh) {
  const auto on_fd = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  const auto call =
      reinterpret_cast<int (*)(int, unsigned long, ...)>(dlsym(RTLD_DEFAULT, "ioctl"));
  ASSERT_NE(on_fd, nullptr);
  ASSERT_NE(call, nullptr);
  const int source = fresh ? make_sized_memfd(4096) : open_kfd();
  ASSERT_GE(source, 0);
  const int target = dup(source);
  ASSERT_GE(target, 0);
  struct sigaction action {
  }, old_action{};
  action.sa_handler = +[](int) { pthread_exit(nullptr); };
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSYS, &action, &old_action), 0);
  std::barrier pause(2);
  std::jthread writer([&] {
    on_fd(
        [](int, void *arg) {
          auto &gate = *static_cast<std::barrier<> *>(arg);
          gate.arrive_and_wait();
          gate.arrive_and_wait();
        },
        &pause);
    EXPECT_EQ(dup2(source, target), target);
  });
  pause.arrive_and_wait();
  if (fresh) {
    check_exit_during_close_probe(target);
  }
  for (bool input : {false, true}) {
    WorkerSyscall state;
    bool returned = false;
    std::jthread waiter([&] {
      state.attach();
      kfd_ioctl_get_version_args version{};
      if (fresh && input) {
        (void)mmap(nullptr, 4096, PROT_READ, MAP_SHARED, target, 0);
      } else if (fresh) {
        (void)dup2(source, target);
      } else if (input) {
        kfd_ioctl_import_dmabuf_args imported{};
        imported.dmabuf_fd = target;
        (void)call(source, AMDKFD_IOC_IMPORT_DMABUF, &imported);
      } else {
        (void)call(target, AMDKFD_IOC_GET_VERSION, &version);
      }
      returned = true;
    });
    const bool blocked = state.wait_for(SYS_futex) >= 0;
    EXPECT_TRUE(blocked);
    if (blocked) {
      if (fresh) {
        check_fresh_child_startup();
      }
      EXPECT_EQ(pthread_kill(waiter.native_handle(), SIGSYS), 0);
      waiter.join();
    }
    if (!blocked) {
      pause.arrive_and_wait();
      writer.join();
      waiter.join();
      return;
    }
    EXPECT_FALSE(returned);
  }
  pause.arrive_and_wait();
  writer.join();
  EXPECT_EQ(sigaction(SIGSYS, &old_action, nullptr), 0);
  if (!fresh) {
    EXPECT_TRUE(kfd_version_ok(target));
  }
  EXPECT_EQ(close(target), 0);
  EXPECT_EQ(close(source), 0);
}

TEST(InterposerDupTest, RouteWaitAllowsThreadExitFromSignal) {
  check_exit_during_swap(/*fresh=*/false);
}

// After interrupted mmap and dup2 waiters have joined, no private
// aliases or admissions should prevent a later child from starting.
TEST(InterposerFreshForkTest, ExitedWaitersAllowChildStartup) {
  check_exit_during_swap(/*fresh=*/true);
  check_fresh_child_startup();

  // Linux has detached the borrowed socket, but the redirecting
  // thread can exit in its native SO_LINGER wait without unwinding C++.
  LingeringSocket sock;
  ASSERT_NO_FATAL_FAILURE(sock.connect_and_fill());
  const int file = make_sized_memfd(4096);
  ASSERT_GE(file, 0);
  struct sigaction action {
  }, previous{};
  action.sa_handler = +[](int) { pthread_exit(nullptr); };
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSYS, &action, &previous), 0);
  // Exit after pinning a socket, before registering the redirect.
  // Hold the registry until the redirecting thread is actually waiting.
  auto borrow = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_borrowed"));
  using Acquire = int (*)(void (*)(int, void *), void *);
  auto acquire =
      reinterpret_cast<Acquire>(dlsym(RTLD_DEFAULT, "rj_interposer_test_private_acquisition"));
  ASSERT_NE(borrow, nullptr);
  ASSERT_NE(acquire, nullptr);
  {
    int pair[2];
    ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair), 0);
    WorkerSyscall blocked;
    std::barrier borrowed(2);
    std::atomic<bool> resumed{false};
    int alias = -1;
    auto pin = [&](int fd) {
      alias = fd;
      borrowed.arrive_and_wait();
      borrowed.arrive_and_wait();
      resumed.store(true);
    };
    std::jthread waiter([&] {
      blocked.attach();
      borrow([](int fd, void *arg) { (*static_cast<decltype(pin) *>(arg))(fd); }, &pin);
      (void)dup2(file, pair[0]);
      ADD_FAILURE() << "redirect returned";
    });
    borrowed.arrive_and_wait();
    auto interrupt = [&] {
      borrowed.arrive_and_wait();
      while (!resumed.load()) {
        std::this_thread::yield();
      }
      EXPECT_NE(blocked.wait_for(SYS_futex), -1);
      EXPECT_EQ(pthread_kill(waiter.native_handle(), SIGSYS), 0);
      waiter.join();
    };
    EXPECT_GE(
        acquire([](int, void *arg) { (*static_cast<decltype(interrupt) *>(arg))(); }, &interrupt),
        0);
    EXPECT_GE(alias, 0);
    EXPECT_EQ(syscall(SYS_fcntl, alias, F_GETFD), -1);
    EXPECT_EQ(errno, EBADF);
    EXPECT_EQ(close(pair[0]), 0);
    EXPECT_EQ(close(pair[1]), 0);
    check_fresh_child_startup();
  }
  {
    int pair[2];
    ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair), 0);
    // Interrupt the transfer to close before Linux detaches the alias.
    auto on_fd = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
    ASSERT_NE(on_fd, nullptr);
    struct Handoff {
      FdHook hook;
      int target;
      static void interrupt(int fd, void *arg) {
        auto &self = *static_cast<Handoff *>(arg);
        if (fd == self.target) {
          self.hook(interrupt, arg);
        } else {
          raise(SIGSYS);
        }
      }
    } handoff{on_fd, pair[0]};
    std::jthread([&] {
      on_fd(Handoff::interrupt, &handoff);
      (void)dup2(file, pair[0]);
      ADD_FAILURE() << "socket handoff returned";
    }).join();
    char byte;
    EXPECT_EQ(recv(pair[1], &byte, 1, MSG_DONTWAIT), 0);
    EXPECT_EQ(close(pair[0]), 0);
    EXPECT_EQ(close(pair[1]), 0);
    check_fresh_child_startup();
  }
  bool returned = false;
  std::jthread redirect([&] {
    (void)dup3(file, sock.sender, O_CLOEXEC);
    returned = true;
  });
  const bool detached = sock.detached();
  EXPECT_TRUE(detached);
  if (detached) {
    EXPECT_EQ(pthread_kill(redirect.native_handle(), SIGSYS), 0);
  }
  // Let the private close return. A pending exit must be delivered
  // outside lifecycle and before dup3 returns to the application.
  EXPECT_EQ(close(sock.peer), 0);
  redirect.join();
  EXPECT_FALSE(returned);
  EXPECT_EQ(sigaction(SIGSYS, &previous, nullptr), 0);
  EXPECT_EQ(close(sock.sender), 0);
  EXPECT_EQ(close(file), 0);
  check_fresh_child_startup();
}

TEST(InterposerDupTest, Dup2WaitingForCloseDefersCancellation) {
  const auto on_fd = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  ASSERT_NE(on_fd, nullptr);
  const auto refs =
      reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "rj_interposer_test_local_ref_count"));
  ASSERT_NE(refs, nullptr);
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  const int baseline = refs();
  LingeringSocket sock;
  ASSERT_NO_FATAL_FAILURE(sock.connect_and_fill());
  // Hold close before Linux detaches the slot. Afterwards, the waiting
  // replacement must progress even while the peer keeps close in linger.
  std::barrier pause(2);
  std::jthread closer([&] {
    on_fd(
        [](int, void *arg) {
          auto &gate = *static_cast<std::barrier<> *>(arg);
          gate.arrive_and_wait();
          gate.arrive_and_wait();
        },
        &pause);
    EXPECT_EQ(close(sock.sender), 0);
  });
  pause.arrive_and_wait();
  struct Replacement {
    int source, target;
    std::atomic<int> result{-1};
  } replacement{kfd, sock.sender};
  pthread_t worker;
  ASSERT_EQ(pthread_create(
                &worker, nullptr,
                [](void *arg) -> void * {
                  auto &op = *static_cast<Replacement *>(arg);
                  op.result.store(dup2(op.source, op.target));
                  pthread_testcancel();
                  return nullptr;
                },
                &replacement),
            0);
  // Observe the retain inside dup2 before cancelling the worker.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (refs() == baseline && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  EXPECT_EQ(refs(), baseline + 1);
  EXPECT_EQ(pthread_cancel(worker), 0);
  EXPECT_EQ(replacement.result.load(), -1);
  pause.arrive_and_wait();
  EXPECT_TRUE(sock.detached());
  while (replacement.result.load() < 0 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  EXPECT_EQ(replacement.result.load(), sock.sender);
  EXPECT_EQ(close(sock.peer), 0);
  closer.join();
  void *result = nullptr;
  ASSERT_EQ(pthread_join(worker, &result), 0);
  EXPECT_EQ(result, PTHREAD_CANCELED);
  ASSERT_EQ(replacement.result.load(), sock.sender);
  EXPECT_TRUE(kfd_version_ok(sock.sender));
  EXPECT_EQ(close(sock.sender), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, LingeringCloseDoesNotPinLocalVm) {
  const auto request_shutdown = reinterpret_cast<void (*)()>(
      dlsym(RTLD_DEFAULT, "rj_interposer_test_request_local_shutdown"));
  ASSERT_NE(request_shutdown, nullptr);
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  LingeringSocket sock;
  ASSERT_NO_FATAL_FAILURE(sock.connect_and_fill());
  std::atomic<bool> done{false};
  std::thread closer([&] {
    EXPECT_EQ(close(sock.sender), 0);
    done.store(true);
  });
  EXPECT_TRUE(sock.detached());
  request_shutdown();
  EXPECT_EQ(close(kfd), 0);
  EXPECT_FALSE(done.load());
  EXPECT_EQ(close(sock.peer), 0);
  closer.join();
}

TEST(InterposerDupTest, PrivateKfdOverwriteDuringStartupPreservesRouting) {
  using StartupHook = void (*)(void (*)(int, void *), void *);
  const auto on_start =
      reinterpret_cast<StartupHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_on_kfd_start"));
  ASSERT_NE(on_start, nullptr);
  int ends[2];
  ASSERT_EQ(pipe2(ends, O_NONBLOCK | O_CLOEXEC), 0);
  struct Redirect {
    int source;
    int target = -1;
    bool checked_config = false;
  } redirect{ends[1]};
  const auto on_reader =
      reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  ASSERT_NE(on_reader, nullptr);
  on_reader(
      [](int config, void *arg) {
        auto &r = *static_cast<Redirect *>(arg);
        r.checked_config = true;
        EXPECT_EQ(dup2(r.source, config), -1);
        EXPECT_EQ(errno, EBUSY);
      },
      &redirect);
  on_start(
      [](int fd, void *arg) {
        auto &r = *static_cast<Redirect *>(arg);
        r.target = fd;
        // A concurrent close must leave the unpublished private backing alone.
        std::thread cleanup([&] { EXPECT_EQ(close(fd), 0); });
        cleanup.join();
        EXPECT_GE(fcntl(fd, F_GETFD), 0);
        // A plugin initializer can redirect an fd on the initializing thread.
        EXPECT_EQ(dup2(r.source, fd), fd);
      },
      &redirect);
  const int kfd = open_kfd();
  on_start(nullptr, nullptr);
  EXPECT_TRUE(redirect.checked_config);
  const int target = redirect.target;
  ASSERT_GE(target, 0);
  ASSERT_GE(kfd, 0);
  ASSERT_NE(kfd, target);
  struct stat backing {};
  ASSERT_EQ(fstatat(kfd, "", &backing, AT_EMPTY_PATH), 0);
  EXPECT_FALSE(S_ISFIFO(backing.st_mode));
  EXPECT_TRUE(kfd_version_ok(kfd));
  // A live VM must still provide synthetic DRM before any KFD reopen.
  const int drm = open_drm_render();
  EXPECT_GE(drm, 0);
  if (drm >= 0) {
    EXPECT_EQ(close(drm), 0);
  }
  EXPECT_EQ(close(target), 0);
  EXPECT_EQ(close(ends[1]), 0);
  char byte;
  EXPECT_EQ(read(ends[0], &byte, 1), 0);
  EXPECT_EQ(close(ends[0]), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, KfdOpenReplacesStaleDrmTracking) {
  const int keeper = open_kfd();
  ASSERT_GE(keeper, 0);
  const int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  // Use a slot from the backend's own allocation range, also on the daemon.
  const int slot = open_kfd();
  ASSERT_GE(slot, 0);
  ASSERT_EQ(dup2(drm, slot), slot);
  // libc closes the stream's underlying fd without entering our close hook.
  FILE *drm_stream = fdopen(slot, "r");
  ASSERT_NE(drm_stream, nullptr);
  ASSERT_EQ(fclose(drm_stream), 0);
  const int reopened = open_kfd();
  ASSERT_EQ(reopened, slot);
  EXPECT_TRUE(kfd_version_ok(reopened));
  EXPECT_EQ(close(reopened), 0);
  EXPECT_EQ(close(drm), 0);
  // Reverse the reuse. An old KFD entry would intercept the GEM mmap.
  const std::string path = "/dev/dri/renderD" + std::to_string(configured_drm_render_minor());
  const int stale = dup(keeper);
  ASSERT_GE(stale, 0);
  FILE *kfd_stream = fdopen(stale, "r");
  ASSERT_NE(kfd_stream, nullptr);
  ASSERT_EQ(fclose(kfd_stream), 0);
  const int render = open(path.c_str(), O_RDWR | O_CLOEXEC);
  ASSERT_EQ(render, stale);
  struct stat backing {};
  ASSERT_EQ(fstatat(render, "", &backing, AT_EMPTY_PATH), 0);
  ASSERT_TRUE(S_ISREG(backing.st_mode));
  const int buffer = make_sized_memfd(4096);
  ASSERT_GE(buffer, 0);
  drm_prime_handle prime{};
  prime.fd = buffer;
  ASSERT_EQ(ioctl(render, DRM_IOCTL_PRIME_FD_TO_HANDLE, &prime), 0);
  EXPECT_EQ(close(buffer), 0);
  drm_amdgpu_gem_mmap mapping{};
  mapping.in.handle = prime.handle;
  ASSERT_EQ(ioctl(render, DRM_IOCTL_AMDGPU_GEM_MMAP, &mapping), 0);
  void *mapped =
      mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, render, mapping.out.addr_ptr);
  ASSERT_NE(mapped, MAP_FAILED);
  EXPECT_EQ(munmap(mapped, 4096), 0);
  EXPECT_EQ(gem_close(render, prime.handle), 0);
  EXPECT_EQ(close(render), 0);
  // Ordinary opens can also recycle an alias that libc closed privately.
  // Reopening KFD must neither revive that alias nor clear the keeper.
  for (bool at : {false, true}) {
    const int alias = dup(keeper);
    ASSERT_GE(alias, 0);
    FILE *stream = fdopen(alias, "r");
    ASSERT_NE(stream, nullptr);
    ASSERT_EQ(fclose(stream), 0);
    const int regular = at ? openat(AT_FDCWD, "/dev/zero", O_RDONLY) : open("/dev/zero", O_RDONLY);
    ASSERT_EQ(regular, alias);
    const int next = open_kfd();
    ASSERT_GE(next, 0);
    EXPECT_FALSE(kfd_version_ok(regular));
    EXPECT_TRUE(kfd_version_ok(keeper));
    void *page = mmap(nullptr, 4096, PROT_READ, MAP_SHARED, regular, 0);
    ASSERT_NE(page, MAP_FAILED);
    EXPECT_EQ(munmap(page, 4096), 0);
    EXPECT_EQ(close(next), 0);
    EXPECT_EQ(close(regular), 0);
  }
  // Neither libc's close nor these allocations publish a route. Eventfds
  // can even have the same device and inode as the synthetic descriptor.
  for (bool event : {false, true}) {
    const int alias = dup(keeper);
    ASSERT_GE(alias, 0);
    FILE *stream = fdopen(alias, "r");
    ASSERT_NE(stream, nullptr);
    ASSERT_EQ(fclose(stream), 0);
    int ends[2];
    if (event) {
      ASSERT_EQ(eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK), alias);
    } else {
      ASSERT_EQ(pipe2(ends, O_CLOEXEC), 0);
      ASSERT_EQ(ends[0], alias);
    }
    const int next = open_kfd();
    ASSERT_GE(next, 0);
    EXPECT_TRUE(kfd_version_ok(keeper));
    EXPECT_FALSE(kfd_version_ok(alias));
    const int copy = dup(alias);
    ASSERT_GE(copy, 0);
    EXPECT_FALSE(kfd_version_ok(copy));
    EXPECT_EQ(close(copy), 0);
    EXPECT_EQ(close(alias), 0);
    if (!event) {
      EXPECT_EQ(close(ends[1]), 0);
    }
    EXPECT_EQ(close(next), 0);
  }
  EXPECT_EQ(close(keeper), 0);
}

static int open_kfd_with_backing(int &backing) {
  const auto on_start =
      reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_on_kfd_start"));
  if (!on_start) {
    return -1;
  }
  on_start([](int fd, void *arg) { *static_cast<int *>(arg) = fd; }, &backing);
  const int first = open_kfd();
  on_start(nullptr, nullptr);
  return first;
}

enum class Collision { AfterSwap, SourceClosed, TargetReused, FullTable };

static void check_private_collision(Collision schedule) {
  int backing = -1;
  const int first = open_kfd_with_backing(backing);
  ASSERT_GE(first, 0);
  ASSERT_GE(backing, 0);
  const int ordinary = open("/dev/null", O_RDONLY);
  ASSERT_GE(ordinary, 0);
  // Unlike F_DUPFD, eventfd cannot select a minimum slot and will
  // collide with a pending target when libc frees it.
  const auto hook = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  ASSERT_NE(hook, nullptr);
  const int target = dup(ordinary);
  ASSERT_GE(target, 0);
  ASSERT_EQ(dup2(ordinary, backing), backing);
  const int source = schedule == Collision::SourceClosed ? eventfd(9, EFD_CLOEXEC) : ordinary;
  ASSERT_GE(source, 0);
  struct Reopen {
    FdHook hook;
    Collision schedule;
    int source;
    int fd = -1;
    static void release(int fd) {
      auto *stream = fdopen(fd, "r");
      ASSERT_NE(stream, nullptr);
      ASSERT_EQ(fclose(stream), 0);
    }
    static void collide(int target, void *arg) {
      auto &r = *static_cast<Reopen *>(arg);
      release(target);
      r.fd = open_kfd();
    }
    static void before_swap(int target, void *arg) {
      auto &r = *static_cast<Reopen *>(arg);
      if (r.schedule == Collision::AfterSwap || r.schedule == Collision::FullTable) {
        r.hook(collide, arg);
        return;
      }
      collide(target, arg);
      r.hook(
          [](int slot, void *arg) {
            auto &r = *static_cast<Reopen *>(arg);
            if (r.schedule == Collision::SourceClosed) {
              release(r.source);
            } else {
              release(slot);
              EXPECT_EQ(eventfd(9, EFD_CLOEXEC | EFD_NONBLOCK), slot);
            }
          },
          arg);
    }
  } reopen{hook, schedule, source};
  if (schedule == Collision::FullTable) {
    rlimit saved{};
    ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &saved), 0);
    RestoreLimit restore{saved};
    auto limited = saved;
    limited.rlim_cur = target + 1;
    ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limited), 0);
    hook(Reopen::before_swap, &reopen);
    ASSERT_EQ(dup3(source, target, O_CLOEXEC), target);
    EXPECT_EQ(reopen.fd, -1);
    const int next = open("/dev/null", O_RDONLY);
    EXPECT_EQ(next, target);
    if (next >= 0) {
      EXPECT_EQ(close(next), 0);
    }
    EXPECT_EQ(close(backing), 0);
    EXPECT_EQ(close(first), 0);
    EXPECT_EQ(close(ordinary), 0);
    return;
  }
  if (schedule == Collision::AfterSwap) {
    // Another reservation at the limit rules out allocating above all
    // pending targets. The lower holes are still usable for a reference.
    rlimit saved{};
    ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &saved), 0);
    RestoreLimit restore{saved};
    const int high = fcntl(ordinary, F_DUPFD_CLOEXEC, target + 32);
    ASSERT_GT(high, target);
    auto limited = saved;
    limited.rlim_cur = high + 1;
    ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limited), 0);
    struct Nested {
      Reopen &reopen;
      int target;
    } nested{reopen, target};
    hook(
        [](int, void *arg) {
          const auto &n = *static_cast<Nested *>(arg);
          n.reopen.hook(Reopen::before_swap, &n.reopen);
          EXPECT_EQ(dup3(n.reopen.source, n.target, O_CLOEXEC), n.target);
        },
        &nested);
    ASSERT_EQ(dup2(ordinary, high), high);
    EXPECT_EQ(close(high), 0);
  } else {
    hook(Reopen::before_swap, &reopen);
    ASSERT_EQ(dup3(source, target, O_CLOEXEC), target);
  }
  ASSERT_GE(reopen.fd, 0);
  EXPECT_TRUE(kfd_version_ok(reopen.fd));
  if (schedule == Collision::AfterSwap) {
    EXPECT_EQ(fcntl(target, F_GETFD), -1);
    EXPECT_EQ(errno, EBADF);
  } else {
    eventfd_t count = 0;
    EXPECT_EQ(eventfd_read(target, &count), 0);
    EXPECT_EQ(count, 9u);
    EXPECT_EQ(close(target), 0);
  }
  EXPECT_EQ(close(reopen.fd), 0);
  EXPECT_EQ(close(backing), 0);
  EXPECT_EQ(close(first), 0);
  EXPECT_EQ(close(ordinary), 0);
}

TEST(InterposerDupTest, ReclaimsPrivateBackingAllocatedAfterKernelSwap) {
  check_private_collision(Collision::AfterSwap);
}

TEST(InterposerDupTest, PrivateCollisionPreservesLastVacantSlot) {
  check_private_collision(Collision::FullTable);
}

TEST(InterposerDupTest, PrivateCollisionPreservesDuplicateAfterSourceClose) {
  check_private_collision(Collision::SourceClosed);
}

TEST(InterposerDupTest, PrivateCollisionPreservesReusedEventfd) {
  std::jthread legacy([] {
    rocjitsu::test::set_syscall_error(SYS_fcntl, EINVAL, 1027 /* F_DUPFD_QUERY */);
    check_private_collision(Collision::TargetReused);
  });
}

TEST(InterposerDupTest, PrivateKfdReopenInAStaleSlotSurvivesClose) {
  int backing = -1;
  const int first = open_kfd_with_backing(backing);
  ASSERT_GE(first, 0);
  ASSERT_GE(backing, 0);
  const int ordinary = open("/dev/null", O_RDONLY);
  ASSERT_GE(ordinary, 0);
  ASSERT_EQ(dup2(ordinary, backing), backing);
  FILE *stream = fdopen(first, "r");
  ASSERT_NE(stream, nullptr);
  ASSERT_EQ(fclose(stream), 0);
  const int next = open_kfd();
  ASSERT_GE(next, 0);
  ASSERT_NE(next, first);
  ASSERT_GE(fcntl(first, F_GETFD), 0);
  EXPECT_EQ(close(first), 0);
  EXPECT_GE(fcntl(first, F_GETFD), 0);
  EXPECT_TRUE(kfd_version_ok(next));
  EXPECT_EQ(close(next), 0);
  EXPECT_EQ(close(backing), 0);
  EXPECT_EQ(close(ordinary), 0);
}

TEST(InterposerDupTest, SyncMergeRechecksBothPendingReplacements) {
  const auto hook = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  ASSERT_NE(hook, nullptr);
  const int render = open_drm_render();
  ASSERT_GE(render, 0);
  drm_syncobj_create ready{};
  ready.flags = DRM_SYNCOBJ_CREATE_SIGNALED;
  ASSERT_EQ(ioctl(render, DRM_IOCTL_SYNCOBJ_CREATE, &ready), 0);
  drm_syncobj_handle sync{};
  sync.handle = ready.handle;
  sync.flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE;
  ASSERT_EQ(ioctl(render, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &sync), 0);
  const int first = dup(sync.fd);
  const int second = dup(sync.fd);
  const int ordinary = open("/dev/null", O_RDONLY);
  ASSERT_GE(first, 0);
  ASSERT_GE(second, 0);
  ASSERT_GE(ordinary, 0);

  struct Pause {
    FdHook hook;
    std::barrier<> gate{2};
    static void stop(int, void *arg) {
      auto &gate = static_cast<Pause *>(arg)->gate;
      gate.arrive_and_wait();
      gate.arrive_and_wait();
    }
    std::jthread replace(int source, int target, bool after = false) {
      std::jthread writer([=, this] {
        if (after) {
          hook([](int, void *arg) { static_cast<Pause *>(arg)->hook(stop, arg); }, this);
        } else {
          hook(stop, this);
        }
        EXPECT_EQ(dup2(source, target), target);
      });
      gate.arrive_and_wait();
      return writer;
    }
  } primary{hook}, secondary{hook};
  struct Wait {
    FdHook hook;
    std::atomic<int> slot{-1};
    static void record(int fd, void *arg) {
      auto &wait = *static_cast<Wait *>(arg);
      wait.hook(record, arg);
      wait.slot.store(fd);
      wait.slot.notify_one();
    }
  } wait{hook};

  // While merge waits on the secondary, reserve the primary too.
  auto second_dup = secondary.replace(sync.fd, second);
  std::jthread merger([&] {
    sync_merge_data merge{};
    merge.fd2 = second;
    hook(Wait::record, &wait);
    EXPECT_EQ(ioctl(first, SYNC_IOC_MERGE, &merge), -1);
    EXPECT_EQ(errno, EINVAL);
    wait.slot.store(-2);
    wait.slot.notify_one();
  });
  wait.slot.wait(-1);
  EXPECT_EQ(wait.slot.load(), second);
  auto first_dup = primary.replace(sync.fd, first);
  secondary.gate.arrive_and_wait();
  second_dup.join();
  wait.slot.wait(second);
  EXPECT_EQ(wait.slot.load(), first);
  // Install an ordinary secondary but pause before publishing it. The
  // merger must wait again instead of using the stale secondary fence.
  second_dup = secondary.replace(ordinary, second, true);
  primary.gate.arrive_and_wait();
  first_dup.join();
  wait.slot.wait(first);
  EXPECT_EQ(wait.slot.load(), second);
  secondary.gate.arrive_and_wait();
  second_dup.join();
  merger.join();
  for (int fd : {ordinary, first, second, sync.fd, render}) {
    EXPECT_EQ(close(fd), 0);
  }
}

TEST(InterposerDupTest, SyncFilePublicationSurvivesConcurrentOpenAndReplacement) {
  const auto on_fd = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  ASSERT_NE(on_fd, nullptr);
  const int render = open_drm_render();
  ASSERT_GE(render, 0);
  drm_syncobj_create ready{};
  ready.flags = DRM_SYNCOBJ_CREATE_SIGNALED;
  ASSERT_EQ(ioctl(render, DRM_IOCTL_SYNCOBJ_CREATE, &ready), 0);
  const int source = open("/dev/null", O_RDWR);
  ASSERT_GE(source, 0);
  // Free the first slot in the private backing range after the target
  // check but before the kernel dup. Export will try to claim that slot.
  for (bool success : {false, true}) {
    const int target = fcntl(source, F_DUPFD_CLOEXEC, 4096);
    ASSERT_GE(target, 4096);
    struct Export {
      int render;
      drm_syncobj_handle request{};
    } sync{render};
    sync.request.handle = ready.handle;
    sync.request.flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE;
    sync.request.fd = -1;
    on_fd(
        [](int fd, void *arg) {
          auto &sync = *static_cast<Export *>(arg);
          FILE *stream = fdopen(fd, "r");
          ASSERT_NE(stream, nullptr);
          ASSERT_EQ(fclose(stream), 0);
          EXPECT_EQ(ioctl(sync.render, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &sync.request), 0);
        },
        &sync);
    if (success) {
      ASSERT_EQ(dup2(source, target), target);
    } else {
      EXPECT_EQ(dup3(source, target, O_NONBLOCK), -1);
      EXPECT_EQ(errno, EINVAL);
      EXPECT_EQ(fcntl(target, F_GETFD), -1);
      EXPECT_EQ(errno, EBADF);
    }
    ASSERT_GE(sync.request.fd, 0);
    // A failed dup must not relocate a private backing into its own
    // vacant source slot, turning EBADF into a successful replacement.
    const int vacant = fcntl(source, F_DUPFD_CLOEXEC, 4096);
    ASSERT_GE(vacant, 4096);
    ASSERT_EQ(close(vacant), 0);
    if (success) {
      EXPECT_EQ(dup2(vacant, target + 1), -1);
      EXPECT_EQ(errno, EBADF);
    }
    // Install a newer alias after the sysfs open returns from the kernel.
    on_fd([](int fd, void *arg) { EXPECT_EQ(dup2(*static_cast<int *>(arg), fd), fd); },
          &sync.request.fd);
    const int alias = open("/sys/class/kfd/kfd/topology/nodes/1/gpu_id", O_RDONLY);
    ASSERT_GE(alias, 0);
    drm_syncobj_handle imported{};
    imported.flags = DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE;
    imported.handle = ready.handle;
    imported.fd = alias;
    EXPECT_EQ(ioctl(render, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &imported), 0);
    EXPECT_EQ(close(alias), 0);
    EXPECT_EQ(close(sync.request.fd), 0);
    if (success) {
      EXPECT_EQ(fcntl(target, F_GETFD), 0);
      EXPECT_EQ(close(target), 0);
    }
  }
  EXPECT_EQ(close(source), 0);
  EXPECT_EQ(close(render), 0);
}

TEST(InterposerDupTest, KfdOverwriteBalancesReferences) {
  auto ref_count =
      reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "rj_interposer_test_local_ref_count"));
  ASSERT_NE(ref_count, nullptr);
  const int first = open_kfd();
  ASSERT_GE(first, 0);
  const int refs = ref_count();
  ASSERT_GT(refs, 0);
  const int second = open_kfd();
  ASSERT_GE(second, 0);
  ASSERT_NE(first, second);
  const int ordinary = open("/dev/null", O_RDONLY | O_CLOEXEC);
  ASSERT_GE(ordinary, 0);

  ASSERT_EQ(dup2(first, first), first);
  ASSERT_EQ(dup2(-1, first), -1);
  EXPECT_EQ(errno, EBADF);
  ASSERT_EQ(dup3(second, first, O_NONBLOCK), -1);
  EXPECT_EQ(errno, EINVAL);
  ASSERT_EQ(fcntl(second, F_DUPFD, -1), -1);
  EXPECT_EQ(errno, EINVAL);
  EXPECT_TRUE(kfd_version_ok(first));
  EXPECT_EQ(ref_count(), refs + 1);

  ASSERT_EQ(dup3(second, first, O_CLOEXEC), first);
  EXPECT_TRUE(kfd_version_ok(first));
  EXPECT_EQ(ref_count(), refs + 1);
  ASSERT_EQ(dup2(ordinary, first), first);
  EXPECT_FALSE(kfd_version_ok(first));
  EXPECT_EQ(ref_count(), refs);
  ASSERT_EQ(dup2(second, first), first);
  EXPECT_EQ(close(second), 0);
  EXPECT_EQ(ref_count(), refs);
  EXPECT_TRUE(kfd_version_ok(first));
  EXPECT_EQ(close(first), 0);
  EXPECT_EQ(ref_count(), refs - 1);
  EXPECT_EQ(close(ordinary), 0);
}

TEST(InterposerDupTest, FcntlDupfdReplacesStaleDrmTracking) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int first = open_drm_render();
  if (first < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }
  int stale_fd = dup(first);
  ASSERT_GE(stale_fd, 0);
  int second = open_drm_render();
  ASSERT_GE(second, 0);

  drm_syncobj_create first_syncobj{};
  drm_syncobj_create second_syncobj{};
  ASSERT_EQ(ioctl(first, DRM_IOCTL_SYNCOBJ_CREATE, &first_syncobj), 0);
  ASSERT_EQ(ioctl(second, DRM_IOCTL_SYNCOBJ_CREATE, &second_syncobj), 0);

  // Deliberately bypass the interposed close() so its DRM tracking entry stays
  // stale; the fcntl duplicate below must replace that stale entry safely.
  ASSERT_EQ(syscall(SYS_close, stale_fd), 0);
  int reused = fcntl(second, F_DUPFD_CLOEXEC, stale_fd);
  ASSERT_EQ(reused, stale_fd);

  drm_syncobj_destroy destroy{};
  destroy.handle = second_syncobj.handle;
  EXPECT_EQ(ioctl(reused, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);
  destroy.handle = first_syncobj.handle;
  EXPECT_EQ(ioctl(first, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);

  EXPECT_EQ(close(reused), 0);
  EXPECT_EQ(close(second), 0);
  EXPECT_EQ(close(first), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, NonDrmDuplicatesClearStaleDrmTracking) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int drm = open_drm_render();
  if (drm < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }

  drm_syncobj_create create{};
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_CREATE, &create), 0);
  int ordinary = make_sized_memfd(0x1000);
  ASSERT_GE(ordinary, 0);
  int stale_plain = dup(drm);
  int stale_fcntl = dup(drm);
  ASSERT_GE(stale_plain, 0);
  ASSERT_GE(stale_fcntl, 0);

  // Bypass the interposed close so both DRM entries remain stale, then force
  // ordinary-file duplicates onto those exact numbers. Successful duplication
  // must replace-or-clear tracking rather than preserving the old namespace.
  ASSERT_EQ(syscall(SYS_close, stale_plain), 0);
  ASSERT_EQ(syscall(SYS_close, stale_fcntl), 0);
  int plain = dup(ordinary);
  ASSERT_EQ(plain, stale_plain);
  int fcntl_dup = fcntl(ordinary, F_DUPFD_CLOEXEC, stale_fcntl);
  ASSERT_EQ(fcntl_dup, stale_fcntl);

  drm_syncobj_destroy destroy{};
  destroy.handle = create.handle;
  EXPECT_EQ(ioctl(plain, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), -1);
  EXPECT_EQ(errno, ENOTTY);
  EXPECT_EQ(ioctl(fcntl_dup, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), -1);
  EXPECT_EQ(errno, ENOTTY);
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);

  EXPECT_EQ(close(fcntl_dup), 0);
  EXPECT_EQ(close(plain), 0);
  EXPECT_EQ(close(ordinary), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, DrmCloseReuseRaceNeverMisclassifiesDuplicate) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));

  constexpr int kIterations = 200;
  for (int iteration = 0; iteration < kIterations; ++iteration) {
    SCOPED_TRACE(iteration);
    int drm = open_drm_render();
    ASSERT_GE(drm, 0);
    drm_syncobj_create create{};
    ASSERT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_CREATE, &create), 0);
    struct stat drm_stat {};
    ASSERT_EQ(syscall(SYS_fstat, drm, &drm_stat), 0);

    int replacement = make_sized_memfd(0x1000);
    ASSERT_GE(replacement, 0);

    struct stat replacement_stat {};
    ASSERT_EQ(syscall(SYS_fstat, replacement, &replacement_stat), 0);

    std::barrier start(3);
    // Keep both workers alive until the intended fd operations finish. A worker's
    // runtime teardown may itself open and close temporary descriptors; letting it
    // overlap the other worker's deliberate reuse of the lowest free fd adds an
    // unrelated fd-number ABA race. This barrier is after the syscalls, so it does
    // not order dup() against close()/dup().
    std::barrier workers_finished(2);
    std::atomic<int> duplicated{-1};
    std::atomic<int> duplicate_errno{0};
    std::atomic<int> close_result{-1};
    std::atomic<int> close_errno{0};
    std::atomic<int> reuse_result{-1};
    std::atomic<int> reuse_errno{0};
    std::thread duplicator([&] {
      start.arrive_and_wait();
      errno = 0;
      const int result = dup(drm);
      const int saved_errno = errno;
      duplicated = result;
      duplicate_errno = saved_errno;
      workers_finished.arrive_and_wait();
    });
    std::thread closer([&] {
      start.arrive_and_wait();
      errno = 0;
      const int closed = close(drm);
      const int saved_close_errno = errno;
      int reused;
      int saved_reuse_errno;
      do {
        errno = 0;
        // Let the kernel select a free fd without overwriting runtime descriptors.
        reused = dup(replacement);
        saved_reuse_errno = errno;
      } while (reused < 0 && (saved_reuse_errno == EBUSY || saved_reuse_errno == EINTR));
      close_result = closed;
      close_errno = saved_close_errno;
      reuse_result = reused;
      reuse_errno = saved_reuse_errno;
      workers_finished.arrive_and_wait();
    });
    start.arrive_and_wait();
    duplicator.join();
    closer.join();
    const int duplicate = duplicated.load();
    ASSERT_EQ(close_result.load(), 0)
        << "iteration=" << iteration << " close_errno=" << close_errno.load();
    ASSERT_GE(reuse_result.load(), 0)
        << "iteration=" << iteration << " reuse_errno=" << reuse_errno.load()
        << " duplicated=" << duplicate << " duplicate_errno=" << duplicate_errno.load();
    if (duplicate < 0) {
      EXPECT_EQ(duplicate_errno.load(), EBADF) << "iteration=" << iteration;
    }

    struct stat reused_stat {};
    ASSERT_EQ(syscall(SYS_fstat, reuse_result.load(), &reused_stat), 0)
        << "iteration=" << iteration;
    EXPECT_EQ(reused_stat.st_dev, replacement_stat.st_dev);
    EXPECT_EQ(reused_stat.st_ino, replacement_stat.st_ino);

    if (duplicate >= 0) {
      struct stat duplicate_stat {};
      ASSERT_EQ(syscall(SYS_fstat, duplicate, &duplicate_stat), 0);
      drm_syncobj_destroy destroy{};
      destroy.handle = create.handle;
      if (duplicate_stat.st_dev == drm_stat.st_dev && duplicate_stat.st_ino == drm_stat.st_ino) {
        EXPECT_EQ(ioctl(duplicated.load(), DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);
      } else {
        // The old number may now name the replacement or another thread's
        // temporary file. Neither may inherit the old DRM namespace.
        EXPECT_EQ(ioctl(duplicated.load(), DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), -1);
        EXPECT_EQ(errno, ENOTTY);
      }
      EXPECT_NE(duplicated.load(), reuse_result.load());
      EXPECT_EQ(close(duplicated.load()), 0);
    }

    EXPECT_EQ(close(reuse_result.load()), 0);
    EXPECT_EQ(close(replacement), 0);
  }
  EXPECT_EQ(close(kfd), 0);
}

namespace {

// Read the configured render minor from the synthetic KFD node.
uint32_t configured_drm_render_minor(uint32_t node) {
  std::string key;
  uint32_t minor = 0;
  {
    std::ifstream properties("/sys/class/kfd/kfd/topology/nodes/" + std::to_string(node) +
                             "/properties");
    while (properties >> key) {
      if (key == "drm_render_minor") {
        properties >> minor;
        break;
      }
      std::string value;
      properties >> value;
    }
  }
  return minor;
}

// Require the synthetic descriptor so test ioctls cannot reach a physical GPU.
int open_drm_render(uint32_t node) {
  const uint32_t minor = configured_drm_render_minor(node);
  if (minor < 128 || minor >= 192) {
    errno = ENODEV;
    return -1;
  }

  const std::string path = "/dev/dri/renderD" + std::to_string(minor);
  const int fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
  if (fd < 0) {
    errno = ENODEV;
    return -1;
  }

  // The interposer reports a character device backed by an unlinked regular
  // file. The raw stat prevents test ioctls from reaching a physical device.
  struct stat backing {
  }, reported{};
  if (syscall(SYS_fstat, fd, &backing) != 0 || !S_ISREG(backing.st_mode) || backing.st_nlink != 0 ||
      fstat(fd, &reported) != 0 || !S_ISCHR(reported.st_mode) ||
      reported.st_rdev != makedev(226, minor)) {
    close(fd);
    errno = ENODEV;
    return -1;
  }
  return fd;
}

bool query_drm_device_info(int drm_fd, drm_amdgpu_info_device *device) {
  drm_amdgpu_info query{};
  query.return_pointer = reinterpret_cast<uint64_t>(device);
  query.return_size = sizeof(*device);
  query.query = AMDGPU_INFO_DEV_INFO;
  return ioctl(drm_fd, DRM_IOCTL_AMDGPU_INFO, &query) == 0;
}

// Create an mmap-able, sized stand-in for a dmabuf export fd. PRIME_FD_TO_HANDLE
// fstats the fd for the BO size and later MAP mmaps it, so the fd must be a real
// sized, mappable object; a memfd satisfies both without a KFD allocation.
int make_sized_memfd(size_t size) {
  int fd = memfd_create("rocjitsu_gem_test", MFD_CLOEXEC);
  if (fd < 0) {
    return -1;
  }
  if (ftruncate(fd, static_cast<off_t>(size)) != 0) {
    close(fd);
    return -1;
  }
  return fd;
}

// Mint a stable GEM handle for a dmabuf fd via PRIME_FD_TO_HANDLE on the DRM fd.
bool prime_import(int drm_fd, int dmabuf_fd, uint32_t *handle) {
  drm_prime_handle prime{};
  prime.fd = dmabuf_fd;
  if (ioctl(drm_fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &prime) != 0) {
    return false;
  }
  *handle = prime.handle;
  return true;
}

// DRM_AMDGPU_GEM_VA is a DRM_COMMAND-relative ioctl; build the request number the
// same way libdrm_amdgpu does. Wrapped in a function so the test reads cleanly.
unsigned long DRM_AMDGPU_GEM_VA_request() {
  return DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDGPU_GEM_VA, drm_amdgpu_gem_va);
}

int gem_close(int drm_fd, uint32_t handle) {
  drm_gem_close gc{};
  gc.handle = handle;
  return ioctl(drm_fd, DRM_IOCTL_GEM_CLOSE, &gc);
}

int64_t monotonic_deadline_after(std::chrono::nanoseconds delay) {
  timespec now{};
  if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
    return 0;
  }
  return static_cast<int64_t>(now.tv_sec) * 1'000'000'000LL + now.tv_nsec + delay.count();
}

// Exports a GEM_CREATE buffer, closes its handle, and imports it through the fd
// @p duplicate returns for the export fd. The BO state must survive the close of
// every other reference to the buffer, including the original export fd.
template <typename Duplicate>
void check_prime_import_keeps_the_bo_state(Duplicate duplicate, bool recycle_kfd = false,
                                           bool close_first = false) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  int exporter = open_drm_render();
  ASSERT_GE(exporter, 0);
  int importer = open_drm_render();
  ASSERT_GE(importer, 0);
  drm_amdgpu_gem_create create{};
  create.in.bo_size = 4096;
  create.in.alignment = 65536;
  create.in.domains = AMDGPU_GEM_DOMAIN_CPU;
  create.in.domain_flags = AMDGPU_GEM_CREATE_EXT_COHERENT;
  ASSERT_EQ(ioctl(exporter, DRM_IOCTL_AMDGPU_GEM_CREATE, &create), 0);

  drm_amdgpu_gem_metadata store{};
  store.handle = create.out.handle;
  store.op = AMDGPU_GEM_METADATA_OP_SET_METADATA;
  store.data.tiling_info = 0x11;
  store.data.data_size_bytes = sizeof(uint32_t);
  store.data.data[0] = 0xA1B2C3D4u;
  ASSERT_EQ(ioctl(exporter, DRM_IOCTL_AMDGPU_GEM_METADATA, &store), 0);

  drm_prime_handle prime{};
  prime.handle = create.out.handle;
  prime.flags = DRM_CLOEXEC;
  int stale = -1;
  if (recycle_kfd) {
    stale = dup(kfd);
    ASSERT_GE(stale, 0);
    FILE *stream = fdopen(stale, "r");
    ASSERT_NE(stream, nullptr);
    ASSERT_EQ(fclose(stream), 0);
  }
  ASSERT_EQ(ioctl(exporter, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime), 0);
  if (recycle_kfd) {
    ASSERT_EQ(prime.fd, stale);
  }
  if (close_first) {
    ASSERT_EQ(gem_close(exporter, create.out.handle), 0);
  }
  const int import_fd = duplicate(prime.fd);
  ASSERT_GE(import_fd, 0);
  if (import_fd != prime.fd) {
    EXPECT_EQ(close(prime.fd), 0);
  }
  if (!close_first) {
    ASSERT_EQ(gem_close(exporter, create.out.handle), 0);
  }
  uint32_t imported = 0;
  ASSERT_TRUE(prime_import(importer, import_fd, &imported));
  EXPECT_EQ(close(import_fd), 0);

  drm_amdgpu_gem_metadata query{};
  query.handle = imported;
  query.op = AMDGPU_GEM_METADATA_OP_GET_METADATA;
  ASSERT_EQ(ioctl(importer, DRM_IOCTL_AMDGPU_GEM_METADATA, &query), 0);
  EXPECT_EQ(query.data.tiling_info, 0x11u);
  EXPECT_EQ(query.data.data_size_bytes, sizeof(uint32_t));
  EXPECT_EQ(query.data.data[0], 0xA1B2C3D4u);

  drm_amdgpu_gem_create_in info{};
  drm_amdgpu_gem_op op{};
  op.handle = imported;
  op.op = AMDGPU_GEM_OP_GET_GEM_CREATE_INFO;
  op.value = reinterpret_cast<uint64_t>(&info);
  ASSERT_EQ(ioctl(importer, DRM_IOCTL_AMDGPU_GEM_OP, &op), 0);
  EXPECT_EQ(info.bo_size, 4096u);
  EXPECT_EQ(info.alignment, 65536u);
  EXPECT_EQ(info.domains, static_cast<uint64_t>(AMDGPU_GEM_DOMAIN_CPU));
  EXPECT_EQ(info.domain_flags, static_cast<uint64_t>(AMDGPU_GEM_CREATE_EXT_COHERENT));

  EXPECT_EQ(close(importer), 0);
  EXPECT_EQ(close(exporter), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, PrimePublicationSurvivesKfdReuseAndRedirectedOpen) {
  check_prime_import_keeps_the_bo_state([](int fd) { return fd; }, true);
  const auto on_fd = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  ASSERT_NE(on_fd, nullptr);
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));
  check_prime_import_keeps_the_bo_state([&](int source) {
    const int render = open_drm_render();
    uint32_t handle = 0;
    auto import = [&] {
      pthread_cancel(pthread_self());
      EXPECT_TRUE(prime_import(render, source, &handle));
      pthread_testcancel();
    };
    pthread_t worker;
    const int started = pthread_create(
        &worker, nullptr,
        +[](void *arg) -> void * {
          (*static_cast<decltype(import) *>(arg))();
          return nullptr;
        },
        &import);
    EXPECT_EQ(started, 0);
    if (!started) {
      void *result = nullptr;
      EXPECT_EQ(pthread_join(worker, &result), 0);
      EXPECT_EQ(result, PTHREAD_CANCELED);
      EXPECT_EQ(gem_close(render, handle), 0);
    }
    EXPECT_EQ(close(render), 0);
    return source;
  });
  for (bool via_kfd : {false, true}) {
    int keeper = open_kfd();
    ASSERT_GE(keeper, 0);
    kfd_ioctl_free_memory_of_gpu_args freed{};
    check_prime_import_keeps_the_bo_state(
        [&](int source) {
          const int render = open_drm_render();
          int retained = via_kfd ? -1 : dup(source);
          // Release the input after capture without publishing a new route.
          on_fd(
              [](int fd, void *) {
                EXPECT_EQ(syscall(SYS_close, fd), 0);
                const int fresh = memfd_create("reused-input", MFD_CLOEXEC);
                ASSERT_EQ(fresh, fd);
                EXPECT_EQ(ftruncate(fresh, 8192), 0);
              },
              nullptr);
          if (via_kfd) {
            kfd_ioctl_import_dmabuf_args imported{};
            imported.dmabuf_fd = source;
            imported.gpu_id = gpu_id;
            EXPECT_EQ(ioctl(keeper, AMDKFD_IOC_IMPORT_DMABUF, &imported), 0);
            freed.handle = imported.handle;
            kfd_ioctl_export_dmabuf_args out{};
            out.handle = imported.handle;
            EXPECT_EQ(ioctl(keeper, AMDKFD_IOC_EXPORT_DMABUF, &out), 0);
            retained = out.dmabuf_fd;
          } else {
            uint32_t handle = 0;
            EXPECT_TRUE(prime_import(render, source, &handle));
            EXPECT_EQ(gem_close(render, handle), 0);
          }
          EXPECT_EQ(close(render), 0);
          return retained;
        },
        false, true);
    if (via_kfd) {
      EXPECT_EQ(ioctl(keeper, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
    }
    EXPECT_EQ(close(keeper), 0);
  }
  for (bool via_kfd : {false, true}) {
    const int keeper = open_kfd();
    ASSERT_GE(keeper, 0);
    kfd_ioctl_free_memory_of_gpu_args freed{};
    check_prime_import_keeps_the_bo_state(
        [&](int source) {
          const int target = open("/dev/null", O_RDONLY);
          const int render = open_drm_render();
          struct Import {
            ReuseSlot reuse;
            int render;
            uint32_t gpu_id;
            bool via_kfd;
            std::jthread importer;
            std::atomic<int> waiting{-1};
            kfd_ioctl_import_dmabuf_args imported{};
            static void after_swap(int fd, void *arg) {
              auto &i = *static_cast<Import *>(arg);
              ReuseSlot::replace(fd, &i.reuse);
              i.importer = std::jthread([&i, fd] {
                i.reuse.hook(
                    [](int slot, void *arg) {
                      auto &i = *static_cast<Import *>(arg);
                      i.waiting.store(slot);
                      i.waiting.notify_one();
                    },
                    &i);
                if (i.via_kfd) {
                  i.imported.gpu_id = i.gpu_id;
                  i.imported.dmabuf_fd = fd;
                  EXPECT_EQ(ioctl(i.reuse.slot, AMDKFD_IOC_IMPORT_DMABUF, &i.imported), 0);
                } else {
                  uint32_t handle = 0;
                  EXPECT_TRUE(prime_import(i.render, fd, &handle));
                  EXPECT_EQ(gem_close(i.render, handle), 0);
                }
                i.waiting.store(-2);
                i.waiting.notify_one();
              });
              i.waiting.wait(-1);
              EXPECT_EQ(i.waiting.load(), fd);
            }
          } race{{on_fd, source, open_kfd}, render, gpu_id, via_kfd, {}};
          on_fd([](int,
                   void *arg) { static_cast<Import *>(arg)->reuse.hook(Import::after_swap, arg); },
                &race);
          const int result = dup2(source, target);
          if (race.importer.joinable()) {
            race.importer.join();
          }
          EXPECT_EQ(close(render), 0);
          if (via_kfd) {
            EXPECT_EQ(close(target), 0);
            kfd_ioctl_export_dmabuf_args exported{};
            exported.handle = race.imported.handle;
            EXPECT_EQ(ioctl(source, AMDKFD_IOC_EXPORT_DMABUF, &exported), 0);
            freed.handle = race.imported.handle;
            return static_cast<int>(exported.dmabuf_fd);
          }
          return result;
        },
        false, via_kfd);
    if (via_kfd) {
      EXPECT_EQ(ioctl(keeper, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
    }
    EXPECT_EQ(close(keeper), 0);
  }
  check_prime_import_keeps_the_bo_state([&](int source) {
    on_fd([](int fd, void *arg) { EXPECT_EQ(dup2(*static_cast<int *>(arg), fd), fd); }, &source);
    return open("/sys/class/kfd/kfd/topology/nodes/1/gpu_id", O_RDONLY);
  });
}

// hipMalloc in local mode allocates at a caller VA. Exporting it must keep the
// caller's CPU mapping on the bytes the dmabuf exposes.
void check_dmabuf_export_keeps_cpu_mapping(bool reserve_va) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));
  constexpr size_t kBytes = 4096;
  void *reserved = nullptr;
  if (reserve_va) {
    reserved = mmap(nullptr, kBytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    ASSERT_NE(reserved, MAP_FAILED);
  }
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = reserve_va ? reinterpret_cast<uint64_t>(reserved) : 0x500000000000ull;
  allocation.size = kBytes;
  allocation.gpu_id = gpu_id;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                     KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  void *mapping =
      mmap(reserved, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED | (reserve_va ? MAP_FIXED : 0), kfd,
           static_cast<off_t>(allocation.mmap_offset));
  ASSERT_NE(mapping, MAP_FAILED);
  auto *words = static_cast<volatile uint32_t *>(mapping);
  words[0] = 0x1111u;

  kfd_ioctl_export_dmabuf_args exported{};
  exported.handle = allocation.handle;
  exported.flags = O_CLOEXEC;
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &exported), 0);
  const int dmabuf = static_cast<int>(exported.dmabuf_fd);
  words[0] = 0x2222u;
  EXPECT_EQ(msync(mapping, kBytes, MS_SYNC), 0);
  void *view = mmap(nullptr, kBytes, PROT_READ, MAP_SHARED, dmabuf, 0);
  ASSERT_NE(view, MAP_FAILED);
  EXPECT_EQ(static_cast<const uint32_t *>(view)[0], 0x2222u);

  EXPECT_EQ(munmap(view, kBytes), 0);
  EXPECT_EQ(close(dmabuf), 0);
  EXPECT_EQ(munmap(mapping, kBytes), 0);
  kfd_ioctl_free_memory_of_gpu_args free_args{};
  free_args.handle = allocation.handle;
  EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args), 0);
  EXPECT_EQ(close(kfd), 0);
}

// A 4096-byte KFD allocation exported as a dma-buf. The allocation and its CPU
// reservation stay alive until release().
class KfdExport {
public:
  KfdExport() = default;
  KfdExport(const KfdExport &) = delete;
  KfdExport &operator=(const KfdExport &) = delete;

  int kfd = -1;
  void *reserved = MAP_FAILED;
  uint64_t handle = 0;
  int dmabuf = -1;

  bool create(int kfd_fd, uint32_t flags, uint32_t gpu_id = 0) {
    kfd = kfd_fd;
    if (!gpu_id && !read_gpu_id(gpu_id)) {
      return false;
    }
    reserved = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (reserved == MAP_FAILED) {
      return false;
    }
    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    allocation.va_addr = reinterpret_cast<uint64_t>(reserved);
    allocation.size = 4096;
    allocation.gpu_id = gpu_id;
    allocation.flags = flags;
    if (ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation) != 0) {
      return false;
    }
    handle = allocation.handle;
    kfd_ioctl_export_dmabuf_args exported{};
    exported.handle = handle;
    exported.flags = O_CLOEXEC;
    if (ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &exported) != 0) {
      return false;
    }
    dmabuf = static_cast<int>(exported.dmabuf_fd);
    return true;
  }

  void release() {
    if (handle != 0) {
      kfd_ioctl_free_memory_of_gpu_args free_args{};
      free_args.handle = handle;
      EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args), 0);
    }
    if (reserved != MAP_FAILED) {
      EXPECT_EQ(munmap(reserved, 4096), 0);
    }
  }
};

constexpr uint32_t kPublicVram = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                                 KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;

// Release the target outside the interposer after reservation. A producer
// must establish its file's identity before that slot can be overwritten.
template <typename F, typename After = void (*)(int)>
void with_pending_hole(F make, int minimum = 0, After after = [](int) {}) {
  const auto hook = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  ASSERT_NE(hook, nullptr);
  const int file = make_sized_memfd(4096);
  ASSERT_GE(file, 0);
  ASSERT_EQ(pwrite(file, "original", 8, 0), 8);
  const int target = fcntl(file, F_DUPFD_CLOEXEC, minimum);
  ASSERT_GE(target, 0);
  hook(
      [](int slot, void *arg) {
        auto *stream = fdopen(slot, "r");
        ASSERT_NE(stream, nullptr);
        ASSERT_EQ(fclose(stream), 0);
        (*static_cast<F *>(arg))(slot);
      },
      &make);
  ASSERT_EQ(dup2(file, target), target);
  after(target);
  char bytes[8]{};
  EXPECT_EQ(pread(target, bytes, sizeof(bytes), 0), 8);
  EXPECT_EQ(std::memcmp(bytes, "original", 8), 0);
  drm_version version{};
  EXPECT_EQ(ioctl(target, DRM_IOCTL_VERSION, &version), -1);
  EXPECT_FALSE(kfd_version_ok(target));
  EXPECT_EQ(close(target), 0);
  EXPECT_EQ(close(file), 0);
}

TEST(InterposerDupTest, GuestExportAvoidsPendingTarget) {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  KfdExport buffer;
  ASSERT_TRUE(buffer.create(kfd, kPublicVram));
  kfd_ioctl_export_dmabuf_args exported{};
  exported.handle = buffer.handle;
  with_pending_hole([&](int target) {
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &exported), 0);
    EXPECT_NE(static_cast<int>(exported.dmabuf_fd), target);
  });
  struct stat first {
  }, second{};
  ASSERT_EQ(fstat(buffer.dmabuf, &first), 0);
  ASSERT_EQ(fstat(exported.dmabuf_fd, &second), 0);
  EXPECT_EQ(first.st_dev, second.st_dev);
  EXPECT_EQ(first.st_ino, second.st_ino);
  EXPECT_EQ(close(exported.dmabuf_fd), 0);
  EXPECT_EQ(close(buffer.dmabuf), 0);
  buffer.release();
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDupTest, RemoteOpenAvoidsPendingTargets) {
  // The connection stays above stderr. Redirect its actual number
  // with one vacancy and check that the daemon remains connected.
  const int saved_stdin = fcntl(STDIN_FILENO, F_DUPFD_CLOEXEC, 3);
  ASSERT_GE(saved_stdin, 0);
  ASSERT_EQ(close(STDIN_FILENO), 0);
  const int first = open_kfd();
  ASSERT_GE(first, 0);
  ASSERT_TRUE(kfd_version_ok(first));
  ASSERT_EQ(dup2(saved_stdin, STDIN_FILENO), STDIN_FILENO);
  {
    struct rlimit limit {};
    ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &limit), 0);
    RestoreLimit restore(limit);
    const int last = fcntl(saved_stdin, F_DUPFD_CLOEXEC, 3);
    ASSERT_GE(last, 0);
    ASSERT_EQ(close(last), 0);
    limit.rlim_cur = static_cast<rlim_t>(last + 1);
    ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limit), 0);
    int connection = -1;
    for (int fd = 3; fd < last; ++fd) {
      sockaddr_un peer{};
      socklen_t length = sizeof(peer);
      if (getpeername(fd, reinterpret_cast<sockaddr *>(&peer), &length) == 0 &&
          peer.sun_family == AF_UNIX && std::string_view(peer.sun_path).ends_with("/daemon.sock")) {
        connection = fd;
      }
    }
    ASSERT_GE(connection, 3);
    EXPECT_EQ(dup2(saved_stdin, connection), connection);
    EXPECT_TRUE(kfd_version_ok(first));
    EXPECT_EQ(close(connection), 0);
  }
  EXPECT_EQ(close(saved_stdin), 0);
  ASSERT_TRUE(kfd_version_ok(first));
  // Exercise both the temporary low slot and the preferred public range.
  for (int minimum : {0, first}) {
    int opened = -1;
    with_pending_hole(
        [&](int target) {
          opened = open_kfd();
          EXPECT_NE(opened, target);
        },
        minimum);
    ASSERT_GE(opened, 0);
    EXPECT_TRUE(kfd_version_ok(opened));
    EXPECT_EQ(close(opened), 0);
  }
  with_pending_hole([&](int slot) {
    for (bool stream : {false, true}) {
      FILE *maps = stream ? fopen("/proc/self/maps", "r") : nullptr;
      if (stream) {
        ASSERT_NE(maps, nullptr);
      }
      const int fd = stream ? fileno(maps) : open("/proc/self/maps", O_RDONLY);
      ASSERT_GE(fd, 0);
      EXPECT_NE(fd, slot);
      std::array<char, 4096> buffer{};
      std::string contents;
      ssize_t n;
      while ((n = read(fd, buffer.data(), buffer.size())) > 0) {
        contents.append(buffer.data(), static_cast<size_t>(n));
      }
      EXPECT_EQ(n, 0);
      EXPECT_NE(contents.find("/dev/kfd"), std::string::npos);
      EXPECT_EQ(contents.find("rocjitsu_remote_kfd"), std::string::npos);
      EXPECT_EQ(stream ? fclose(maps) : close(fd), 0);
    }
  });
  KfdExport buffer;
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));
  // An unsuccessful allocation must leave the daemon's SVM
  // permissions untouched, even when no reply fd can be installed.
  auto *region = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(region, MAP_FAILED);
  alignas(kfd_ioctl_svm_args)
      std::array<std::byte, sizeof(kfd_ioctl_svm_args) + sizeof(kfd_ioctl_svm_attribute)>
          storage{};
  auto *svm = reinterpret_cast<kfd_ioctl_svm_args *>(storage.data());
  const auto svm_request =
      (AMDKFD_IOC_SVM & ~(_IOC_SIZEMASK << _IOC_SIZESHIFT)) | (storage.size() << _IOC_SIZESHIFT);
  svm->start_addr = reinterpret_cast<uintptr_t>(region);
  svm->size = 4096;
  svm->op = KFD_IOCTL_SVM_OP_SET_ATTR;
  svm->nattr = 1;
  svm->attrs[0] = {KFD_IOCTL_SVM_ATTR_NO_ACCESS, gpu_id};
  ASSERT_EQ(ioctl(first, svm_request, svm), 0);
  kfd_ioctl_alloc_memory_of_gpu_args user{};
  user.va_addr = user.mmap_offset = svm->start_addr;
  user.size = svm->size;
  user.gpu_id = gpu_id;
  user.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  rlimit saved{};
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &saved), 0);
  const int hole = dup(first);
  ASSERT_GE(hole, 0);
  ASSERT_EQ(close(hole), 0);
  auto limited = saved;
  // Exercise both exhaustion and a private minimum outside the limit.
  for (const int limit : {hole, 3}) {
    limited.rlim_cur = limit;
    ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limited), 0);
    const int rc = ioctl(first, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &user);
    const int error = errno;
    ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &saved), 0);
    EXPECT_EQ(rc, -1);
    EXPECT_EQ(error, EMFILE);
    EXPECT_EQ(user.handle, 0u);
  }
  svm->op = KFD_IOCTL_SVM_OP_GET_ATTR;
  svm->attrs[0].type = KFD_IOCTL_SVM_ATTR_ACCESS;
  ASSERT_EQ(ioctl(first, svm_request, svm), 0);
  EXPECT_EQ(svm->attrs[0].type, KFD_IOCTL_SVM_ATTR_NO_ACCESS);
  EXPECT_EQ(munmap(region, 4096), 0);
  with_pending_hole(
      [&](int target) {
        ASSERT_TRUE(buffer.create(first, kPublicVram, gpu_id));
        EXPECT_NE(buffer.dmabuf, target);
      },
      0,
      [&](int) {
        EXPECT_EQ(close(buffer.dmabuf), 0);
        buffer.release();
      });
  EXPECT_EQ(close(first), 0);
}

// A private factory cannot depend on a live standard slot when a
// native close has already started and may detach it at any moment.
void check_closing_output() {
  const auto acquire = reinterpret_cast<int (*)(void (*)(int, void *), void *)>(
      dlsym(RTLD_DEFAULT, "rj_interposer_test_private_acquisition"));
  const auto hook = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  ASSERT_NE(acquire, nullptr);
  ASSERT_NE(hook, nullptr);
  // libc close_range bypasses the registry. The guard's number
  // can already belong to a different open, including an O_PATH.
  const int input = dup(STDIN_FILENO);
  ASSERT_GE(input, 3);
  for (int mode : {O_RDONLY, O_PATH | O_DIRECTORY | O_CLOEXEC}) {
    ASSERT_EQ(close(STDIN_FILENO), 0);
    int next = -1;
    auto reuse = [&] {
      ASSERT_EQ(syscall(SYS_close_range, 0u, 0u, 0u), 0);
      next = open(mode == O_RDONLY ? "/dev/zero" : "/", mode);
    };
    EXPECT_GE(acquire([](int, void *arg) { (*static_cast<decltype(reuse) *>(arg))(); }, &reuse), 3);
    EXPECT_EQ(next, STDIN_FILENO);
    EXPECT_GE(fcntl(next, F_GETFD), 0);
    if (mode == O_RDONLY) {
      char value = 'x';
      EXPECT_EQ(read(next, &value, 1), 1);
      EXPECT_EQ(value, 0);
    }
    EXPECT_EQ(dup2(input, STDIN_FILENO), STDIN_FILENO);
  }
  EXPECT_EQ(close(input), 0);
  const int saved = fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, 3);
  ASSERT_GE(saved, 0);
  ASSERT_EQ(fflush(stdout), 0);
  bool created = false;
  auto attempt = [&] {
    int result = acquire([](int, void *p) { *static_cast<bool *>(p) = true; }, &created);
    return result < 0 ? errno : 0;
  };
  int error = 0;
  auto closing = [&] { error = attempt(); };
  hook([](int, void *arg) { (*static_cast<decltype(closing) *>(arg))(); }, &closing);
  EXPECT_EQ(close(STDOUT_FILENO), 0);
  EXPECT_EQ(dup2(saved, STDOUT_FILENO), STDOUT_FILENO);
  EXPECT_EQ(error, EBUSY);
  EXPECT_FALSE(created);

  // An independent close may take a moment to enter the kernel.
  // Unlike the reentrant call above, acquisition can wait for it.
  std::barrier closing_now(2);
  std::jthread clobber([&] {
    hook(
        [](int, void *context) {
          static_cast<std::barrier<> *>(context)->arrive_and_wait();
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        },
        &closing_now);
    close(STDOUT_FILENO);
  });
  closing_now.arrive_and_wait();
  error = attempt();
  clobber.join();
  EXPECT_EQ(dup2(saved, STDOUT_FILENO), STDOUT_FILENO);
  EXPECT_EQ(error, 0);
  EXPECT_TRUE(created);
  created = false;

  int pipefd[2];
  ASSERT_EQ(pipe(pipefd), 0);
  const int size = fcntl(pipefd[1], F_GETPIPE_SZ);
  ASSERT_GT(size, 0);
  std::vector<char> bytes(size);
  ASSERT_EQ(write(pipefd[1], bytes.data(), size), size);
  ASSERT_EQ(dup2(pipefd[1], STDOUT_FILENO), STDOUT_FILENO);
  FILE *stream = fdopen(STDOUT_FILENO, "w");
  ASSERT_NE(stream, nullptr);
  ASSERT_EQ(setvbuf(stream, nullptr, _IOFBF, 4096), 0);
  ASSERT_GE(fputs("blocked", stream), 0);
  WorkerSyscall state;
  int closed = -1;
  std::jthread worker([&] {
    state.attach();
    closed = fclose(stream);
  });
  const auto writing = state.wait_for(SYS_write);
  // The pipe must stay blocked until a real cold open and allocation
  // complete. Report failures only after restoring output.
  error = attempt();
  const int kfd = open_kfd();
  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.size = 4096;
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  const bool allocated = kfd >= 0 && read_gpu_id(alloc.gpu_id) &&
                         ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc) == 0;
  EXPECT_EQ(dup2(saved, STDOUT_FILENO), STDOUT_FILENO);
  EXPECT_EQ(attempt(), 0);
  const auto drained = read(pipefd[0], bytes.data(), size);
  worker.join();
  EXPECT_EQ(dup2(saved, STDOUT_FILENO), STDOUT_FILENO);
  EXPECT_EQ(writing, STDOUT_FILENO);
  EXPECT_EQ(error, 0);
  EXPECT_TRUE(allocated);
  if (allocated) {
    kfd_ioctl_free_memory_of_gpu_args freed{};
    freed.handle = alloc.handle;
    EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  }
#ifdef __GLIBC__
  // A flush of every stream holds glibc's list lock while writing.
  // A simultaneous fclose of an unrelated input needs that lock
  // before detaching fd 0. Allocation must not wait for the drain.
  enum CloseInput { Vacant, ReuseVacant, Replace, Release };
  for (const auto mode : {Vacant, ReuseVacant, Replace, Release}) {
    const bool absent = mode == Vacant || mode == ReuseVacant;
    if (!allocated) {
      break;
    }
    const int input = dup(STDIN_FILENO);
    ASSERT_GE(input, 0);
    const int null = open("/dev/null", O_RDONLY);
    ASSERT_GE(null, 0);
    ASSERT_EQ(dup2(null, STDIN_FILENO), STDIN_FILENO);
    ASSERT_EQ(close(null), 0);
    FILE *in = fdopen(STDIN_FILENO, "r");
    ASSERT_NE(in, nullptr);
    int blocked[2];
    ASSERT_EQ(pipe(blocked), 0);
    const int capacity = fcntl(blocked[1], F_GETPIPE_SZ);
    ASSERT_GT(capacity, 0);
    bytes.resize(capacity);
    ASSERT_EQ(write(blocked[1], bytes.data(), capacity), capacity);
    FILE *out = fdopen(blocked[1], "w");
    ASSERT_NE(out, nullptr);
    ASSERT_EQ(setvbuf(out, nullptr, _IOFBF, 4096), 0);
    ASSERT_GE(fputs("flush", out), 0);
    WorkerSyscall writer, closer;
    std::barrier ready(2), begin(2);
    std::atomic<bool> invoked{false};
    std::jthread closing_input([&] {
      closer.attach();
      ready.arrive_and_wait();
      begin.arrive_and_wait();
      invoked = true;
      fclose(in);
    });
    ready.arrive_and_wait();
    std::jthread flushing([&] {
      writer.attach();
      fflush(nullptr);
    });
    const auto blocked_write = writer.wait_for(SYS_write);
    if (absent) {
      EXPECT_EQ(close(STDIN_FILENO), 0);
    }
    auto start_close = [&] {
      begin.arrive_and_wait();
      while (!invoked) {
        std::this_thread::yield();
      }
      return closer.wait_for(SYS_futex);
    };
    long waiting = -1;
    if (mode == Vacant) {
      // The factory temporarily fills a vacant slot. Wait until
      // fclose has crossed the registry and reached the libc list.
      auto pause = [&] { waiting = start_close(); };
      const auto rc =
          acquire([](int, void *arg) { (*static_cast<decltype(pause) *>(arg))(); }, &pause);
      EXPECT_GE(rc, 0);
      if (rc < 0 && !invoked) {
        begin.arrive_and_wait();
      }
      const long registry = waiting;
      const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
      while (waiting == registry && std::chrono::steady_clock::now() < until) {
        waiting = closer.wait_for(SYS_futex);
      }
      EXPECT_NE(waiting, registry);
    } else {
      waiting = start_close();
    }
    // If libc detached before waiting for the list, the new file
    // reuses fd 0 with exactly the same identity. Exercise both
    // holding the new file and releasing it during the flush.
    const int reused = mode == ReuseVacant ? open("/dev/zero", O_RDONLY | O_CLOEXEC)
                                           : (absent ? -1 : creat("/dev/null", 0600));
    if (mode == Release) {
      EXPECT_EQ(close(reused), 0);
    }
    alloc.va_addr = alloc.handle = 0;
    auto next = std::async(std::launch::async,
                           [&] { return ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc); });
    const auto completed = next.wait_for(std::chrono::seconds(3));
    const auto n = read(blocked[0], bytes.data(), capacity);
    flushing.join();
    closing_input.join();
    const int rc = next.get();
    if (mode == ReuseVacant) {
      EXPECT_EQ(reused, STDIN_FILENO);
      char byte = 'x';
      EXPECT_EQ(read(reused, &byte, 1), 1);
      EXPECT_EQ(byte, 0);
      EXPECT_EQ(close(reused), 0);
    }
    if (mode == Replace) {
      EXPECT_GE(reused, 0);
      EXPECT_EQ(close(reused), 0);
    }
    EXPECT_EQ(dup2(input, STDIN_FILENO), STDIN_FILENO);
    EXPECT_EQ(close(input), 0);
    EXPECT_EQ(fclose(out), 0);
    EXPECT_EQ(close(blocked[0]), 0);
    EXPECT_EQ(blocked_write, blocked[1]);
    EXPECT_NE(waiting, -1);
    EXPECT_EQ(n, capacity);
    EXPECT_EQ(completed, std::future_status::ready);
    EXPECT_EQ(rc, 0);
    if (!rc) {
      kfd_ioctl_free_memory_of_gpu_args freed{};
      freed.handle = alloc.handle;
      EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
    }
  }
#endif
  if (kfd >= 0) {
    EXPECT_EQ(close(kfd), 0);
  }
  EXPECT_GT(drained, 0);
  EXPECT_EQ(closed, 0);
  EXPECT_EQ(attempt(), 0);
  EXPECT_TRUE(created);

#if defined(__GLIBC__)
  if (strverscmp(gnu_get_libc_version(), "2.44") >= 0) {
    // Native close detaches before leaving the global stream list.
    // A blocked global flush can itself depend on that detachment.
    int ending[2];
    ASSERT_EQ(pipe(ending), 0);
    ASSERT_EQ(dup2(ending[1], STDOUT_FILENO), STDOUT_FILENO);
    ASSERT_EQ(close(ending[1]), 0);
    FILE *last = fdopen(STDOUT_FILENO, "w");
    ASSERT_NE(last, nullptr);
    char buffer[8];
    ASSERT_EQ(read(pipefd[0], buffer, 7), 7);
    bytes.resize(size);
    ASSERT_EQ(write(pipefd[1], bytes.data(), size), size);
    FILE *payload = fdopen(dup(pipefd[1]), "w");
    ASSERT_NE(payload, nullptr);
    ASSERT_EQ(setvbuf(payload, nullptr, _IOFBF, 4096), 0);
    ASSERT_GE(fputs("data", payload), 0);
    WorkerSyscall sending;
    std::jthread flushing([&] {
      sending.attach();
      fflush(nullptr);
    });
    const auto blocked_fd = sending.wait_for(SYS_write);
    std::jthread ending_output([&] { fclose(last); });
    pollfd end{ending[0], POLLIN, 0};
    const int observed = poll(&end, 1, 1000);
    const auto consumed = read(pipefd[0], bytes.data(), size);
    flushing.join();
    ending_output.join();
    EXPECT_EQ(dup2(saved, STDOUT_FILENO), STDOUT_FILENO);
    EXPECT_EQ(blocked_fd, fileno(payload));
    EXPECT_EQ(observed, 1);
    EXPECT_NE(end.revents & POLLHUP, 0);
    EXPECT_EQ(consumed, size);
    EXPECT_EQ(fclose(payload), 0);
    EXPECT_EQ(close(ending[0]), 0);
  }
#endif

  // Even when the native close succeeds, an earlier write failure
  // must still reach the caller.
  const int full = open("/dev/full", O_WRONLY);
  ASSERT_GE(full, 0);
  ASSERT_EQ(dup2(full, STDOUT_FILENO), STDOUT_FILENO);
  stream = fdopen(STDOUT_FILENO, "w");
  ASSERT_NE(stream, nullptr);
  EXPECT_GE(fputs("buffered", stream), 0);
  EXPECT_EQ(fclose(stream), EOF);
  EXPECT_EQ(errno, ENOSPC);
  EXPECT_EQ(dup2(saved, STDOUT_FILENO), STDOUT_FILENO);
  EXPECT_EQ(close(full), 0);
  EXPECT_EQ(close(saved), 0);
  EXPECT_EQ(close(pipefd[0]), 0);
  EXPECT_EQ(close(pipefd[1]), 0);
}

enum class ChildReuse {
  OtherPipe,
  OriginalPipe,
  Rights,
  Batch,
  Waiting,
  WaitingBatch,
  Released,
  Duplicate
};
void check_reused_child_slot(int kfd, ChildReuse kind, bool high = false) {
  const bool waiting = kind == ChildReuse::Waiting || kind == ChildReuse::WaitingBatch ||
                       kind == ChildReuse::Released;
  const bool batch = kind == ChildReuse::Batch || kind == ChildReuse::WaitingBatch;
  const bool message = waiting || batch || kind == ChildReuse::Rights;
  const int input = high ? open("/dev/null", O_RDONLY) : dup(STDIN_FILENO);
  ASSERT_GE(input, 3);
  int gate[2];
  ASSERT_EQ(pipe(gate), 0);
  ASSERT_EQ(fcntl(gate[1], F_SETFD, FD_CLOEXEC), 0);
  const auto command = "read token </proc/self/fd/" + std::to_string(gate[0]);
  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.size = 4096;
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_TRUE(read_gpu_id(alloc.gpu_id));
  if (!high) {
    ASSERT_EQ(close(STDIN_FILENO), 0);
  }
  if (!high && kind == ChildReuse::OtherPipe) {
    static volatile sig_atomic_t observed = 0;
    struct sigaction action {
    }, old{};
    action.sa_handler = [](int) {
      const int saved = errno;
      observed = fcntl(STDIN_FILENO, F_GETFD) < 0 && errno == EBADF;
      errno = saved;
    };
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGUSR1, &action, &old) == 0) {
      observed = 0;
      EXPECT_EQ(raise(SIGUSR1), 0);
      EXPECT_EQ(observed, 1);
      EXPECT_EQ(sigaction(SIGUSR1, &old, nullptr), 0);
    } else {
      ADD_FAILURE() << "installing signal handler";
    }
  }
  FILE *child = popen(command.c_str(), "re");
  ASSERT_NE(child, nullptr);
  const int slot = fileno(child);
  if (high) {
    EXPECT_GE(slot, 3);
  } else {
    EXPECT_EQ(slot, STDIN_FILENO);
  }
  const bool duplicate = kind == ChildReuse::Duplicate;
  const int original = waiting || duplicate || kind == ChildReuse::OriginalPipe ? dup(slot) : -1;
  int sockets[2]{-1, -1};
  char value = 'f';
  iovec iov{&value, 1};
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
  mmsghdr packet{};
  auto &msg = packet.msg_hdr;
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;
  msg.msg_control = control;
  msg.msg_controllen = sizeof(control);
  if (message) {
    EXPECT_EQ(socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, sockets), 0);
    auto *header = CMSG_FIRSTHDR(&msg);
    header->cmsg_len = CMSG_LEN(sizeof(int));
    header->cmsg_level = SOL_SOCKET;
    header->cmsg_type = SCM_RIGHTS;
    int source = waiting ? original : STDIN_FILENO;
    memcpy(CMSG_DATA(header), &source, sizeof(source));
    if (!waiting) {
      EXPECT_EQ(sendmsg(sockets[0], &msg, 0), 1);
    }
  }
  WorkerSyscall state;
  std::jthread receiver;
  auto receive = [&] {
    alignas(cmsghdr) char received_control[sizeof(control)]{};
    char data;
    iovec input_buffer{&data, 1};
    mmsghdr reply{};
    reply.msg_hdr.msg_control = received_control;
    reply.msg_hdr.msg_controllen = sizeof(received_control);
    reply.msg_hdr.msg_iov = &input_buffer;
    reply.msg_hdr.msg_iovlen = 1;
    if (waiting) {
      state.attach();
    }
    int flags = waiting ? 0 : MSG_DONTWAIT;
    EXPECT_EQ(batch ? recvmmsg(sockets[1], &reply, 1, flags, nullptr)
                    : recvmsg(sockets[1], &reply.msg_hdr, flags),
              1);
    int received = -1;
    if (auto *header = CMSG_FIRSTHDR(&reply.msg_hdr)) {
      memcpy(&received, CMSG_DATA(header), sizeof(received));
    }
    EXPECT_EQ(received, slot);
  };
  if (waiting) {
    receiver = std::jthread(receive);
    EXPECT_EQ(state.wait_for(batch ? SYS_recvmmsg : SYS_recvmsg), sockets[1]);
  }
  static std::atomic<bool> entered;
  if (duplicate) {
    entered = false;
    receiver = std::jthread([&] {
      const auto locked = reinterpret_cast<void (*)(void (*)(int))>(
          dlsym(RTLD_DEFAULT, "rj_interposer_test_locked_dup"));
      locked([](int) {
        entered = true;
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (syscall(SYS_fcntl, STDIN_FILENO, F_GETFD) >= 0 &&
               std::chrono::steady_clock::now() < until) {
          std::this_thread::yield();
        }
      });
      const int fd = dup(original);
      EXPECT_EQ(fd, STDIN_FILENO);
      EXPECT_EQ(close(fd), 0);
    });
    while (!entered) {
      std::this_thread::yield();
    }
  }
  // No spare fd is available to mark the closing pipe.
  std::optional<RestoreLimit> restore;
  if (kind == ChildReuse::WaitingBatch) {
    rlimit limit{};
    if (getrlimit(RLIMIT_NOFILE, &limit) == 0) {
      restore.emplace(limit);
      limit.rlim_cur = 3;
      EXPECT_EQ(setrlimit(RLIMIT_NOFILE, &limit), 0);
    }
  }
  std::jthread waiter([&] { EXPECT_EQ(pclose(child), 0); });
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!duplicate &&
         (message || high ? syscall(SYS_fcntl, slot, F_GETFD) : fcntl(slot, F_GETFD)) >= 0 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  restore.reset();
  if (message) {
    // The caller observed no vacancy through the interposer.
    if (waiting) {
      EXPECT_EQ(sendmsg(sockets[0], &msg, 0), 1);
      receiver.join();
      if (kind == ChildReuse::Released) {
        EXPECT_EQ(close(STDIN_FILENO), 0);
      }
    } else {
      receive();
    }
  } else if (high) {
    int pipes[2];
    if (pipe2(pipes, O_CLOEXEC) == 0) {
      EXPECT_EQ(pipes[0], slot);
      EXPECT_EQ(close(pipes[1]), 0);
    } else {
      ADD_FAILURE() << "could not reuse child slot";
    }
  } else if (duplicate) {
    receiver.join();
  } else if (original >= 0) {
    // Reinstall the original pipe without an interposed open stamp,
    // as when it comes back through SCM_RIGHTS.
    EXPECT_EQ(syscall(SYS_fcntl, original, F_DUPFD_CLOEXEC, 0), STDIN_FILENO);
  } else {
    FILE *second = popen("true", "re");
    EXPECT_NE(second, nullptr);
    if (second) {
      EXPECT_EQ(fileno(second), STDIN_FILENO);
      EXPECT_EQ(pclose(second), 0);
    }
  }
  auto next = std::async(std::launch::async, [&] {
    auto allocate = [&] { return ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc); };
    if (!high) {
      return allocate();
    }
    // The source now belongs to this caller. An independent allocation
    // has to progress even with both pclose and dup2 still pending.
    int result = -1;
    auto during = [&] { result = allocate(); };
    const auto hook = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
    if (!hook) {
      return -1;
    }
    hook([](int, void *arg) { (*static_cast<decltype(during) *>(arg))(); }, &during);
    EXPECT_EQ(dup2(slot, input), input);
    return result;
  });
  const auto completed = next.wait_for(std::chrono::seconds(3));
  EXPECT_EQ(write(gate[1], "x\n", 2), 2);
  waiter.join();
  const int allocated = next.get();
  for (int socket : sockets) {
    if (socket >= 0) {
      close(socket);
    }
  }
  EXPECT_EQ(completed, std::future_status::ready);
  if (original >= 0) {
    EXPECT_EQ(close(original), 0);
  }
  if (high) {
    EXPECT_EQ(close(slot), 0);
  } else {
    EXPECT_EQ(dup2(input, STDIN_FILENO), STDIN_FILENO);
  }
  EXPECT_EQ(close(input), 0);
  EXPECT_EQ(close(gate[0]), 0);
  EXPECT_EQ(close(gate[1]), 0);
  ASSERT_EQ(allocated, 0);
  kfd_ioctl_free_memory_of_gpu_args freed{};
  freed.handle = alloc.handle;
  EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
}

void check_startup_during_native_fifo_wait(bool simulator) {
  rocjitsu::test::ScopedTempDirectory dir;
  ASSERT_TRUE(dir.initialize("rj-fifo-"));
  const auto path = dir.path() + "/fifo";
  ASSERT_EQ(mkfifo(path.c_str(), 0600), 0);
  const int in = dup(STDIN_FILENO), out = dup(STDOUT_FILENO);
  ASSERT_GE(in, 3);
  ASSERT_GE(out, 3);
  WorkerSyscall state;
  std::barrier start(2);
  FILE *fifo = nullptr;
  std::jthread reader([&] {
    state.attach();
    start.arrive_and_wait();
    start.arrive_and_wait();
    fifo = freopen64(path.c_str(), "re", fdopen(STDIN_FILENO, "r"));
  });
  start.arrive_and_wait();
  EXPECT_EQ(close(STDOUT_FILENO), 0);
  start.arrive_and_wait();
  EXPECT_NE(state.wait_for(SYS_openat, true), -1);
  const int ordinary = open("/dev/null", O_RDWR);
  if (ordinary >= 0) {
    close(ordinary);
  }
  const int kfd = open_kfd();
  const int error = errno;
  const bool works = kfd >= 0 && kfd_version_ok(kfd);
  if (works && simulator) {
    uint32_t id = 0;
    EXPECT_TRUE(read_gpu_id(id));
    for (uint64_t offset : {rocjitsu::KFD_MMAP_TYPE_EVENTS,
                            rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(id)}) {
      void *view =
          mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, kfd, static_cast<off_t>(offset));
      EXPECT_NE(view, MAP_FAILED);
      if (view != MAP_FAILED) {
        munmap(view, 8192);
      }
    }
  }
  if (kfd >= 0) {
    close(kfd);
  }
  EXPECT_EQ(dup2(out, STDOUT_FILENO), STDOUT_FILENO);
  const int peer = open(path.c_str(), O_RDWR | O_NONBLOCK);
  reader.join();
  EXPECT_GE(peer, 0);
  EXPECT_EQ(ordinary, STDOUT_FILENO);
  EXPECT_TRUE(works) << strerror(error);
  EXPECT_NE(fifo, nullptr);
  if (fifo) {
    fclose(fifo);
  }
  close(peer);
  EXPECT_EQ(dup2(in, STDIN_FILENO), STDIN_FILENO);
  close(in);
  close(out);
}

TEST(InterposerDupTest, GuestStartupDuringNativeFifoWait) {
  check_startup_during_native_fifo_wait(false);
}

TEST(InterposerDupTest, StartupDuringNativeFifoWait) {
  check_startup_during_native_fifo_wait(true);
}

TEST(InterposerDupTest, ProducersAvoidPendingTargets) {
  check_fifo_open_with_vacancy();
  check_closing_output();
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  for (auto reuse : {ChildReuse::OtherPipe, ChildReuse::OriginalPipe, ChildReuse::Rights,
                     ChildReuse::Batch, ChildReuse::Waiting, ChildReuse::WaitingBatch,
                     ChildReuse::Released, ChildReuse::Duplicate}) {
    check_reused_child_slot(kfd, reuse);
  }
  for (auto reuse : {ChildReuse::Waiting, ChildReuse::OtherPipe}) {
    check_reused_child_slot(kfd, reuse, true);
  }
  {
    const int blank = open("/dev/null", O_WRONLY);
    ASSERT_GE(blank, 0);
    VacantOutput output;
    ASSERT_TRUE(output.prepare());
    ASSERT_EQ(dup2(blank, STDOUT_FILENO), STDOUT_FILENO);
    const auto hook = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
    ASSERT_NE(hook, nullptr);
    hook(
        [](int slot, void *arg) {
          auto *stream = fdopen(slot, "w");
          ASSERT_NE(stream, nullptr);
          EXPECT_EQ(fclose(stream), 0);
          const int node = open_drm_render();
          ASSERT_GE(node, 0);
          EXPECT_NE(node, slot);
          EXPECT_EQ(fflush(static_cast<FILE *>(arg)), EOF);
          EXPECT_EQ(errno, EBADF);
          EXPECT_EQ(close(node), 0);
        },
        output.pending);
    EXPECT_EQ(dup2(blank, STDOUT_FILENO), STDOUT_FILENO);
    EXPECT_EQ(close(STDOUT_FILENO), 0);
    EXPECT_EQ(close(blank), 0);
  }
  int render = -1;
  with_pending_hole([&](int target) {
    render = open_drm_render();
    EXPECT_NE(render, target);
  });
  ASSERT_GE(render, 0);
  with_pending_hole([](int slot) {
    std::jthread([&] {
      rocjitsu::test::set_syscall_error(SYS_memfd_create, ENOSYS);
      const int fallback = open_drm_render();
      EXPECT_GE(fallback, 0);
      EXPECT_NE(fallback, slot);
      EXPECT_EQ(close(fallback), 0);
    }).join();
  });
  std::jthread([] {
    const std::string node = "/dev/dri/renderD" + std::to_string(configured_drm_render_minor());
    rocjitsu::test::set_syscall_error(SYS_statx, EIO);
    EXPECT_EQ(open(node.c_str(), O_RDWR | O_CLOEXEC), -1);
    EXPECT_EQ(errno, EIO);
  }).join();
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));
  for (uint64_t offset : {rocjitsu::KFD_MMAP_TYPE_EVENTS,
                          rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(gpu_id)}) {
    auto view = [&] {
      return mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, kfd,
                  static_cast<off_t>(offset));
    };
    void *first = MAP_FAILED;
    with_pending_hole(
        [&](int) {
          first = view();
          EXPECT_NE(first, MAP_FAILED);
        },
        4096,
        [&](int) {
          ASSERT_NE(first, MAP_FAILED);
          void *second = view();
          ASSERT_NE(second, MAP_FAILED);
          *static_cast<unsigned char *>(second) = 42;
          EXPECT_EQ(*static_cast<unsigned char *>(first), 42);
          EXPECT_EQ(munmap(second, 4096), 0);
          EXPECT_EQ(munmap(first, 4096), 0);
        });
  }
  drm_syncobj_create ready{};
  ready.flags = DRM_SYNCOBJ_CREATE_SIGNALED;
  ASSERT_EQ(ioctl(render, DRM_IOCTL_SYNCOBJ_CREATE, &ready), 0);
  drm_syncobj_handle fence{};
  fence.handle = ready.handle;
  fence.flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE;
  with_pending_hole([&](int target) {
    ASSERT_EQ(ioctl(render, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &fence), 0);
    EXPECT_NE(fence.fd, target);
  });
  eventfd_t count = 0;
  EXPECT_EQ(eventfd_read(fence.fd, &count), 0);
  EXPECT_EQ(count, 1u);
  EXPECT_EQ(close(fence.fd), 0);

  KfdExport buffer;
  const int predicted = fcntl(kfd, F_DUPFD_CLOEXEC, 4096);
  ASSERT_GE(predicted, 0);
  ASSERT_EQ(close(predicted), 0);
  ASSERT_TRUE(buffer.create(kfd, kPublicVram));
  const int replacement = make_sized_memfd(4096);
  ASSERT_GE(replacement, 0);
  ASSERT_GE(fcntl(predicted, F_GETFD), 0);
  ASSERT_EQ(dup2(replacement, predicted), predicted);
  const int copied = dup(predicted);
  ASSERT_GE(copied, 0);
  ASSERT_EQ(close(copied), 0);
  kfd_ioctl_import_dmabuf_args imported{};
  ASSERT_TRUE(read_gpu_id(imported.gpu_id));
  imported.dmabuf_fd = buffer.dmabuf;
  auto check_import = [&](uint64_t handle, int slot) {
    kfd_ioctl_export_dmabuf_args again{};
    again.handle = handle;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &again), 0);
    struct stat file {
    }, other{};
    ASSERT_EQ(fstat(again.dmabuf_fd, &file), 0);
    ASSERT_EQ(fstat(slot, &other), 0);
    EXPECT_FALSE(file.st_dev == other.st_dev && file.st_ino == other.st_ino);
    EXPECT_EQ(close(again.dmabuf_fd), 0);
    kfd_ioctl_free_memory_of_gpu_args freed{};
    freed.handle = handle;
    EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  };
  with_pending_hole([&](int) { ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_IMPORT_DMABUF, &imported), 0); }, 0,
                    [&](int slot) { check_import(imported.handle, slot); });
  kfd_ioctl_ipc_export_handle_args ipc{};
  ipc.gpu_id = gpu_id;
  ipc.handle = buffer.handle;
  {
    // A private export into a vacated source would let dup2 hand
    // the caller an unintended writable alias of the buffer.
    const int source = dup(replacement);
    ASSERT_GE(source, 0);
    auto *view = static_cast<char *>(
        mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, buffer.dmabuf, 0));
    ASSERT_NE(view, MAP_FAILED);
    *view = 'V';
    auto export_after_close = [&] {
      auto *stream = fdopen(source, "r");
      ASSERT_NE(stream, nullptr);
      ASSERT_EQ(fclose(stream), 0);
      auto request = ipc;
      EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_IPC_EXPORT_HANDLE, &request), 0);
      EXPECT_EQ(fcntl(source, F_GETFD), -1);
    };
    auto hook = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
    ASSERT_NE(hook, nullptr);
    hook([](int, void *p) { (*static_cast<decltype(export_after_close) *>(p))(); },
         &export_after_close);
    EXPECT_EQ(dup2(source, replacement), -1);
    EXPECT_EQ(errno, EBADF);
    EXPECT_EQ(pwrite(replacement, "X", 1, 0), 1);
    EXPECT_EQ(*view, 'V');
    EXPECT_EQ(munmap(view, 4096), 0);
  }
  const int private_slot = dup(replacement);
  ASSERT_GE(private_slot, 0);
  ASSERT_EQ(close(private_slot), 0);
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_IPC_EXPORT_HANDLE, &ipc), 0);
  ASSERT_GE(fcntl(private_slot, F_GETFD), 0);
  // A private alias may already occupy a stale ordinary source before
  // the duplicate installs its exclusion.
  check_stale_notifier(kfd, private_slot);
  kfd_ioctl_get_dmabuf_info_args private_info{};
  private_info.dmabuf_fd = private_slot;
  EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_GET_DMABUF_INFO, &private_info), -1);
  EXPECT_EQ(errno, EBADF);
  auto stale = imported;
  stale.dmabuf_fd = private_slot;
  stale.handle = 0;
  EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_IMPORT_DMABUF, &stale), -1);
  EXPECT_EQ(errno, EBADF);
  EXPECT_EQ(stale.handle, 0u);
  void *leaked = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, private_slot, 0);
  EXPECT_EQ(leaked, MAP_FAILED);
  EXPECT_EQ(errno, EBADF);
  if (leaked != MAP_FAILED) {
    EXPECT_EQ(munmap(leaked, 4096), 0);
  }
  auto *view = static_cast<char *>(mmap(nullptr, 4096, PROT_READ, MAP_SHARED, buffer.dmabuf, 0));
  ASSERT_NE(view, MAP_FAILED);
  EXPECT_EQ(*view, 'V');
  EXPECT_EQ(munmap(view, 4096), 0);
  EXPECT_EQ(dup(private_slot), -1);
  EXPECT_EQ(errno, EBADF);
  EXPECT_EQ(fcntl(private_slot, F_DUPFD_CLOEXEC, 3), -1);
  EXPECT_EQ(errno, EBADF);
  EXPECT_EQ(dup2(private_slot, replacement), -1);
  EXPECT_EQ(errno, EBADF);
  ASSERT_EQ(dup2(replacement, private_slot), private_slot);
  kfd_ioctl_ipc_import_handle_args shared{};
  shared.gpu_id = gpu_id;
  std::memcpy(shared.share_handle, ipc.share_handle, sizeof(shared.share_handle));
  with_pending_hole([&](int) { ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_IPC_IMPORT_HANDLE, &shared), 0); },
                    0, [&](int slot) { check_import(shared.handle, slot); });
  shared.va_addr = reinterpret_cast<uint64_t>(buffer.reserved);
  with_pending_hole([&](int) {
    EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_IPC_IMPORT_HANDLE, &shared), -1);
    EXPECT_EQ(errno, EINVAL);
  });
  EXPECT_EQ(close(private_slot), 0);
  // A keeper can allocate a socket below the pending slot and then
  // deliver a GEM backing into the second hole.
  drm_amdgpu_gem_create bo{};
  bo.in.bo_size = 4096;
  bo.in.domains = AMDGPU_GEM_DOMAIN_CPU;
  const int low = dup(replacement);
  ASSERT_GE(low, 0);
  with_pending_hole(
      [&](int) {
        EXPECT_EQ(close(low), 0);
        EXPECT_EQ(ioctl(render, DRM_IOCTL_AMDGPU_GEM_CREATE, &bo), 0);
      },
      0, [&](int) { EXPECT_EQ(gem_close(render, bo.out.handle), 0); });
  kfd_ioctl_export_dmabuf_args exported{};
  exported.handle = buffer.handle;
  with_pending_hole([&](int target) {
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &exported), 0);
    EXPECT_NE(static_cast<int>(exported.dmabuf_fd), target);
  });
  drm_prime_handle prime{};
  ASSERT_TRUE(prime_import(render, exported.dmabuf_fd, &prime.handle));
  with_pending_hole([&](int target) {
    ASSERT_EQ(ioctl(render, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime), 0);
    EXPECT_NE(prime.fd, target);
  });
  EXPECT_EQ(close(prime.fd), 0);
  EXPECT_EQ(gem_close(render, prime.handle), 0);
  EXPECT_EQ(close(exported.dmabuf_fd), 0);
  EXPECT_EQ(close(buffer.dmabuf), 0);
  buffer.release();
  EXPECT_GE(fcntl(predicted, F_GETFD), 0);
  EXPECT_EQ(close(predicted), 0);
  EXPECT_EQ(close(replacement), 0);

  const int zero = open("/dev/zero", O_RDONLY);
  ASSERT_GE(zero, 0);
  void *map = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(map, MAP_FAILED);
  for (int minimum : {0, zero + 32}) {
    with_pending_hole(
        [&](int target) {
          rlimit saved{};
          ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &saved), 0);
          RestoreLimit restore{saved};
          if (minimum) {
            auto limited = saved;
            limited.rlim_cur = target + 1;
            ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limited), 0);
          }
          ASSERT_EQ(mmap(map, 4096, PROT_READ, MAP_FIXED | MAP_PRIVATE, zero, 0), map);
          EXPECT_EQ(*static_cast<char *>(map), 0);
        },
        minimum);
  }
  EXPECT_EQ(munmap(map, 4096), 0);
  EXPECT_EQ(close(zero), 0);
  EXPECT_EQ(close(render), 0);
  EXPECT_EQ(close(kfd), 0);
}

// Opens /dev/null after @p expected_fd was freed and expects the interposer to treat
// it as the plain character device it is, not as a DRM file.
void expect_plain_dev_null_on(int expected_fd) {
  const int null_fd = open("/dev/null", O_RDWR | O_CLOEXEC);
  ASSERT_EQ(null_fd, expected_fd);
  struct stat st {};
  ASSERT_EQ(fstat(null_fd, &st), 0);
  EXPECT_EQ(major(st.st_rdev), 1u);
  EXPECT_EQ(minor(st.st_rdev), 3u);
  drm_version version{};
  errno = 0;
  EXPECT_EQ(ioctl(null_fd, DRM_IOCTL_VERSION, &version), -1);
  drm_amdgpu_info_device device{};
  EXPECT_FALSE(query_drm_device_info(null_fd, &device));
  EXPECT_EQ(close(null_fd), 0);
}

// The domain the interposer reports for @p handle, which follows the allocation
// flags the import received.
uint64_t gem_domains(int drm, uint32_t handle) {
  drm_amdgpu_gem_create_in info{};
  drm_amdgpu_gem_op op{};
  op.handle = handle;
  op.op = AMDGPU_GEM_OP_GET_GEM_CREATE_INFO;
  op.value = reinterpret_cast<uint64_t>(&info);
  if (ioctl(drm, DRM_IOCTL_AMDGPU_GEM_OP, &op) != 0) {
    return ~uint64_t{0};
  }
  return info.domains;
}

// Runs @p duplicate on a public-VRAM KFD export and imports the result. The import
// must see the export's flags whichever descriptor reaches PRIME first.
template <typename Duplicate>
void check_kfd_export_flags_survive_duplication(Duplicate duplicate, bool close_original) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  KfdExport buffer;
  ASSERT_TRUE(buffer.create(kfd, kPublicVram));
  const int copy = duplicate(buffer.dmabuf);
  ASSERT_GE(copy, 0);
  if (close_original && copy != buffer.dmabuf) {
    ASSERT_EQ(close(buffer.dmabuf), 0);
  }

  uint32_t from_copy = 0;
  ASSERT_TRUE(prime_import(drm, copy, &from_copy));
  EXPECT_EQ(gem_domains(drm, from_copy), static_cast<uint64_t>(AMDGPU_GEM_DOMAIN_VRAM));
  if (!close_original && copy != buffer.dmabuf) {
    uint32_t from_original = 0;
    ASSERT_TRUE(prime_import(drm, buffer.dmabuf, &from_original));
    EXPECT_EQ(gem_domains(drm, from_original), static_cast<uint64_t>(AMDGPU_GEM_DOMAIN_VRAM));
    EXPECT_EQ(gem_domains(drm, from_copy), static_cast<uint64_t>(AMDGPU_GEM_DOMAIN_VRAM));
    EXPECT_EQ(gem_close(drm, from_original), 0);
    EXPECT_EQ(close(buffer.dmabuf), 0);
  }
  EXPECT_EQ(gem_close(drm, from_copy), 0);
  EXPECT_EQ(close(copy), 0);
  buffer.release();
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

std::string mapping_dump_flags(void *address) {
  std::ifstream smaps("/proc/self/smaps");
  std::string line;
  bool selected = false;
  while (std::getline(smaps, line)) {
    unsigned long begin = 0, end = 0;
    if (std::sscanf(line.c_str(), "%lx-%lx", &begin, &end) == 2) {
      selected = reinterpret_cast<uintptr_t>(address) >= begin &&
                 reinterpret_cast<uintptr_t>(address) < end;
    }
    if (selected && line.starts_with("VmFlags:")) {
      return line + " ";
    }
  }
  return {};
}

} // namespace

TEST(InterposerDrmTest, ReportsDrmVersionAndUserQueueMask) {
  const int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  drm_version version{};
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_VERSION, &version), 0);
  EXPECT_EQ(version.version_major, 3);
  EXPECT_EQ(version.version_minor, 59);
  EXPECT_EQ(version.version_patchlevel, 0);

  drm_amdgpu_info_device device{};
  device.userq_ip_mask = ~0u;
  EXPECT_TRUE(query_drm_device_info(drm, &device));
  EXPECT_EQ(device.userq_ip_mask, 0u);
  EXPECT_EQ(close(drm), 0);
}

TEST(InterposerDrmTest, VramGemAllocationsStartZeroed) {
  const int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  constexpr size_t kSize = 8192;

  for (int allocation = 0; allocation < 2; ++allocation) {
    SCOPED_TRACE(allocation);
    drm_amdgpu_gem_create create{};
    create.in.bo_size = kSize;
    create.in.domains = AMDGPU_GEM_DOMAIN_VRAM;
    create.in.domain_flags = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED;
    ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_CREATE, &create), 0);
    drm_amdgpu_gem_mmap offset{};
    offset.in.handle = create.out.handle;
    ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_MMAP, &offset), 0);
    void *view = mmap(nullptr, kSize, PROT_READ | PROT_WRITE, MAP_SHARED, drm,
                      static_cast<off_t>(offset.out.addr_ptr));
    ASSERT_NE(view, MAP_FAILED);
    const auto *bytes = static_cast<const uint8_t *>(view);
    EXPECT_TRUE(std::all_of(bytes, bytes + kSize, [](uint8_t byte) { return byte == 0; }));
    std::memset(view, 0xa7, kSize);
    EXPECT_EQ(munmap(view, kSize), 0);
    drm_gem_close release{};
    release.handle = create.out.handle;
    EXPECT_EQ(ioctl(drm, DRM_IOCTL_GEM_CLOSE, &release), 0);
  }
  EXPECT_EQ(close(drm), 0);
}

TEST(InterposerDrmTest, DeviceInfoReportsActiveCuCount) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));

  int drm = open_drm_render();
  ASSERT_GE(drm, 0);

  drm_amdgpu_info_device device{};
  ASSERT_TRUE(query_drm_device_info(drm, &device));
  EXPECT_EQ(device.device_id, 30112u);
  EXPECT_EQ(device.cu_active_number, 256u);

  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

namespace {

// Both interfaces of one device describe the same GPU VA: the KFD reports the last valid low
// address and libdrm's VA manager receives the exclusive end, with the upper half past the hole.
void expect_kfd_and_drm_gpuvm_end(uint64_t low_half_end) {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  const int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  std::array<kfd_process_device_apertures, 8> apertures{};
  kfd_ioctl_get_process_apertures_new_args args{};
  args.kfd_process_device_apertures_ptr = reinterpret_cast<uint64_t>(apertures.data());
  args.num_of_nodes = apertures.size();
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &args), 0);
  ASSERT_GE(args.num_of_nodes, 1u);
  drm_amdgpu_info_device device{};
  ASSERT_TRUE(query_drm_device_info(drm, &device));
  EXPECT_EQ(apertures[0].gpuvm_limit, low_half_end - 1);
  EXPECT_EQ(device.virtual_address_max, apertures[0].gpuvm_limit + 1);
  EXPECT_EQ(device.high_va_offset, ~(low_half_end - 1));
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

} // namespace

// gfx1250 translates 57-bit VAs, so a mapping above 2^47 fits in both interfaces.
TEST(InterposerDrmTest, Gfx1250KfdAndDrmReportTheSameGpuvmEnd) {
  expect_kfd_and_drm_gpuvm_end(uint64_t{1} << 56);
}

// GC 12.0, like every GC version before 12.1, translates 48-bit VAs.
TEST(InterposerDrmTest, Gfx1201KfdAndDrmReportTheSameGpuvmEnd) {
  expect_kfd_and_drm_gpuvm_end(uint64_t{1} << 47);
}

TEST(InterposerDrmTest, Gfx10CuBitmapMatchesActiveCount) {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  const int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  drm_amdgpu_info_device device{};
  ASSERT_TRUE(query_drm_device_info(drm, &device));
  ASSERT_TRUE(device.device_id == 0x731fu || device.device_id == 0x73bfu);
  const uint32_t expected_cus = device.device_id == 0x731fu ? 40u : 72u;
  EXPECT_EQ(device.cu_active_number, expected_cus);
  ASSERT_EQ(device.num_shader_engines, device.device_id == 0x731fu ? 2u : 4u);
  ASSERT_EQ(device.num_shader_arrays_per_engine, 2u);
  ASSERT_EQ(device.num_cu_per_sh, 10u);
  uint32_t total = 0;
  for (const auto &row : device.cu_bitmap) {
    for (uint32_t mask : row) {
      EXPECT_EQ(mask >> device.num_cu_per_sh, 0u);
      total += std::popcount(mask);
    }
  }
  EXPECT_EQ(total, expected_cus);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

// This test uses an explicit 256-MiB aperture, smaller than physical VRAM.
TEST(InterposerDrmTest, PartialVramApertureLimitsCpuAccessibleQueries) {
  constexpr uint64_t kTotalVram = 463856467968ull;
  constexpr uint64_t kVisibleVram = 256ull << 20;
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  int drm = open_drm_render();
  ASSERT_GE(drm, 0);

  drm_amdgpu_info_vram_gtt vram_gtt{};
  drm_amdgpu_info query{};
  query.query = AMDGPU_INFO_VRAM_GTT;
  query.return_pointer = reinterpret_cast<uint64_t>(&vram_gtt);
  query.return_size = sizeof(vram_gtt);
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_INFO, &query), 0);
  EXPECT_EQ(vram_gtt.vram_size, kTotalVram);
  EXPECT_EQ(vram_gtt.vram_cpu_accessible_size, kVisibleVram);

  drm_amdgpu_memory_info memory{};
  query.query = AMDGPU_INFO_MEMORY;
  query.return_pointer = reinterpret_cast<uint64_t>(&memory);
  query.return_size = sizeof(memory);
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_INFO, &query), 0);
  EXPECT_EQ(memory.vram.total_heap_size, kTotalVram);
  EXPECT_EQ(memory.vram.usable_heap_size, kTotalVram);
  EXPECT_EQ(memory.vram.max_allocation, kTotalVram);
  EXPECT_EQ(memory.cpu_accessible_vram.total_heap_size, kVisibleVram);
  EXPECT_EQ(memory.cpu_accessible_vram.usable_heap_size, kVisibleVram);
  EXPECT_EQ(memory.cpu_accessible_vram.max_allocation, kVisibleVram);
  EXPECT_EQ(memory.cpu_accessible_vram.total_heap_size, vram_gtt.vram_cpu_accessible_size);

  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, OpensWithinCurrentDescriptorLimit) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));

  struct rlimit original {};
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &original), 0);
  RestoreLimit restore{original};
  constexpr rlim_t kSoftNofileLimit = 256;
  struct rlimit limited = original;
  limited.rlim_cur = std::min<rlim_t>(original.rlim_cur, kSoftNofileLimit);
  ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limited), 0);

  // A render open should use an available descriptor, even when 512 is outside
  // the process limit. Its duplicate must retain routing after the original closes.
  int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  EXPECT_LT(static_cast<rlim_t>(drm), limited.rlim_cur);
  EXPECT_EQ(fcntl(drm, F_GETFD), FD_CLOEXEC);
  int duplicate = fcntl(drm, F_DUPFD_CLOEXEC, 0);
  ASSERT_GE(duplicate, 0);
  EXPECT_EQ(close(drm), 0);
  drm_amdgpu_info_device device{};
  EXPECT_TRUE(query_drm_device_info(duplicate, &device));
  drm_amdgpu_gem_create create{};
  create.in.bo_size = 4096;
  create.in.domains = AMDGPU_GEM_DOMAIN_GTT;
  ASSERT_EQ(ioctl(duplicate, DRM_IOCTL_AMDGPU_GEM_CREATE, &create), 0);
  drm_gem_close release{};
  release.handle = create.out.handle;
  EXPECT_EQ(ioctl(duplicate, DRM_IOCTL_GEM_CLOSE, &release), 0);
  EXPECT_EQ(close(duplicate), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, AllocationFailsWhenBackingDescriptorsAreExhausted) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));
  void *reserved = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(reserved, MAP_FAILED);
  struct rlimit original {};
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &original), 0);
  RestoreLimit restore{original};
  struct rlimit limited = original;
  limited.rlim_cur = std::min<rlim_t>(original.rlim_cur, rlim_t{256});
  ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limited), 0);
  std::vector<int> fillers;
  int fd;
  while ((fd = open("/dev/null", O_RDONLY | O_CLOEXEC)) >= 0) {
    fillers.push_back(fd);
  }
  const int exhaustion_error = errno;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = reinterpret_cast<uint64_t>(reserved);
  allocation.size = 4096;
  allocation.gpu_id = gpu_id;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  errno = 0;
  const int result = ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation);
  const int allocation_error = errno;
  for (int filler : fillers) {
    EXPECT_EQ(close(filler), 0);
  }
  EXPECT_EQ(setrlimit(RLIMIT_NOFILE, &original), 0);
  EXPECT_EQ(exhaustion_error, EMFILE);
  EXPECT_EQ(result, -1);
  EXPECT_EQ(allocation_error, EMFILE);
  if (result == 0) {
    kfd_ioctl_free_memory_of_gpu_args free_args{};
    free_args.handle = allocation.handle;
    EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args), 0);
  }
  EXPECT_EQ(munmap(reserved, 4096), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, MappingFlagsMatchBackingCapabilities) {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  const int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  drm_amdgpu_gem_create create{};
  create.in.bo_size = 2 * page;
  create.in.domains = AMDGPU_GEM_DOMAIN_GTT;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_CREATE, &create), 0);
  drm_amdgpu_gem_mmap offset{};
  offset.in.handle = create.out.handle;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_MMAP, &offset), 0);
  drm_prime_handle prime{};
  prime.handle = create.out.handle;
  prime.flags = DRM_CLOEXEC | DRM_RDWR;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime), 0);
  const char *force_token = std::getenv("RJ_TEST_FORCE_TOKEN_BACKING");
  const bool token = force_token && std::strcmp(force_token, "1") == 0;
  for (const bool exported : {false, true}) {
    SCOPED_TRACE(exported);
    const int fd = exported ? prime.fd : drm;
    const off_t mapping_offset = exported ? 0 : static_cast<off_t>(offset.out.addr_ptr);
    if (token) {
      for (const unsigned unsupported :
           {unsigned(MAP_LOCKED), unsigned(MAP_HUGETLB), unsigned(MAP_GROWSDOWN),
            unsigned(MAP_POPULATE), unsigned(MAP_NORESERVE), unsigned(MAP_STACK), 1u << 31}) {
        SCOPED_TRACE(unsupported);
        void *view = mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_SHARED | unsupported, fd,
                          mapping_offset);
        const int error = errno;
        EXPECT_EQ(view, MAP_FAILED);
        EXPECT_EQ(error, EINVAL);
        if (view != MAP_FAILED) {
          EXPECT_EQ(munmap(view, page), 0);
        }
      }
    } else {
      void *view = mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_NORESERVE, fd,
                        mapping_offset);
      ASSERT_NE(view, MAP_FAILED);
      EXPECT_EQ(munmap(view, page), 0);
    }
    void *view = mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_SHARED, fd, mapping_offset);
    ASSERT_NE(view, MAP_FAILED);
    auto *word = static_cast<uint32_t *>(view);
    if (exported) {
      EXPECT_EQ(*word, 0x12345678u);
    } else {
      *word = 0x12345678;
    }
    EXPECT_EQ(munmap(view, page), 0);
  }
  EXPECT_EQ(close(prime.fd), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, GemMetadataRoundTripsOnABuffer) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  drm_amdgpu_gem_create create{};
  create.in.bo_size = 4096;
  create.in.alignment = 4096;
  create.in.domains = AMDGPU_GEM_DOMAIN_VRAM;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_CREATE, &create), 0);

  drm_amdgpu_gem_metadata query{};
  query.handle = create.out.handle;
  query.op = AMDGPU_GEM_METADATA_OP_GET_METADATA;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_METADATA, &query), 0);
  EXPECT_EQ(query.data.data_size_bytes, 0u);

  drm_amdgpu_gem_metadata store{};
  store.handle = create.out.handle;
  store.op = AMDGPU_GEM_METADATA_OP_SET_METADATA;
  store.data.tiling_info = 0x11;
  store.data.data_size_bytes = sizeof(uint32_t);
  store.data.data[0] = 0xA1B2C3D4u;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_METADATA, &store), 0);

  drm_amdgpu_gem_metadata again{};
  again.handle = create.out.handle;
  again.op = AMDGPU_GEM_METADATA_OP_GET_METADATA;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_METADATA, &again), 0);
  EXPECT_EQ(again.data.tiling_info, 0x11u);
  EXPECT_EQ(again.data.data_size_bytes, sizeof(uint32_t));
  EXPECT_EQ(again.data.data[0], 0xA1B2C3D4u);

  drm_amdgpu_gem_metadata missing{};
  missing.handle = 0;
  missing.op = AMDGPU_GEM_METADATA_OP_GET_METADATA;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_METADATA, &missing), -1);
  EXPECT_EQ(errno, ENOENT);

  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, GemOpReportsTheCreateSize) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  drm_amdgpu_gem_create create{};
  create.in.bo_size = 8192;
  create.in.alignment = 65536;
  create.in.domains = AMDGPU_GEM_DOMAIN_CPU;
  create.in.domain_flags = AMDGPU_GEM_CREATE_EXT_COHERENT;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_CREATE, &create), 0);

  drm_amdgpu_gem_create_in info{};
  drm_amdgpu_gem_op op{};
  op.handle = create.out.handle;
  op.op = AMDGPU_GEM_OP_GET_GEM_CREATE_INFO;
  op.value = reinterpret_cast<uint64_t>(&info);
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_OP, &op), 0);
  EXPECT_EQ(info.bo_size, 8192u);
  EXPECT_EQ(info.alignment, 65536u);
  EXPECT_EQ(info.domains, static_cast<uint64_t>(AMDGPU_GEM_DOMAIN_CPU));
  EXPECT_EQ(info.domain_flags, static_cast<uint64_t>(AMDGPU_GEM_CREATE_EXT_COHERENT));

  op.value = 1;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_OP, &op), -1);
  EXPECT_EQ(errno, EFAULT);

  drm_amdgpu_gem_create unaligned{};
  unaligned.in.bo_size = 4097;
  unaligned.in.domains = AMDGPU_GEM_DOMAIN_GTT;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_CREATE, &unaligned), 0);
  op.handle = unaligned.out.handle;
  op.value = reinterpret_cast<uint64_t>(&info);
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_OP, &op), 0);
  EXPECT_EQ(info.bo_size, 8192u) << "the query reports the allocated size";

  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, GemOpSetPlacementChangesTheReportedDomain) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  drm_amdgpu_gem_create create{};
  create.in.bo_size = 4096;
  create.in.domains = AMDGPU_GEM_DOMAIN_GTT;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_CREATE, &create), 0);

  drm_amdgpu_gem_op placement{};
  placement.handle = create.out.handle;
  placement.op = AMDGPU_GEM_OP_SET_PLACEMENT;
  placement.value = AMDGPU_GEM_DOMAIN_CPU;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_OP, &placement), 0);

  drm_amdgpu_gem_create_in info{};
  drm_amdgpu_gem_op query{};
  query.handle = create.out.handle;
  query.op = AMDGPU_GEM_OP_GET_GEM_CREATE_INFO;
  query.value = reinterpret_cast<uint64_t>(&info);
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_OP, &query), 0);
  EXPECT_EQ(info.domains, static_cast<uint64_t>(AMDGPU_GEM_DOMAIN_CPU));

  placement.value = uint64_t{1} << 8;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_OP, &placement), -1);
  EXPECT_EQ(errno, EINVAL);

  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, PrimeImportSharesTheBufferAndItsMetadata) {
  rocjitsu::test::close_inherited_test_log();
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  int exporter = open_drm_render();
  ASSERT_GE(exporter, 0);
  int importer = open_drm_render();
  ASSERT_GE(importer, 0);
  drm_amdgpu_gem_create create{};
  create.in.bo_size = 4097;
  create.in.alignment = 4096;
  create.in.domains = AMDGPU_GEM_DOMAIN_VRAM;
  ASSERT_EQ(ioctl(exporter, DRM_IOCTL_AMDGPU_GEM_CREATE, &create), 0);

  drm_amdgpu_gem_mmap source_offset{};
  source_offset.in.handle = create.out.handle;
  ASSERT_EQ(ioctl(exporter, DRM_IOCTL_AMDGPU_GEM_MMAP, &source_offset), 0);
  void *source = mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, exporter,
                      static_cast<off_t>(source_offset.out.addr_ptr));
  ASSERT_NE(source, MAP_FAILED);
  static_cast<uint32_t *>(source)[1025] = 0x5EED5EEDu;

  drm_amdgpu_gem_metadata store{};
  store.handle = create.out.handle;
  store.op = AMDGPU_GEM_METADATA_OP_SET_METADATA;
  store.data.tiling_info = 0x11;
  store.data.data_size_bytes = sizeof(uint32_t);
  store.data.data[0] = 0xA1B2C3D4u;
  ASSERT_EQ(ioctl(exporter, DRM_IOCTL_AMDGPU_GEM_METADATA, &store), 0);

  drm_amdgpu_gem_create_in exported_info{};
  drm_amdgpu_gem_create_in imported_info{};
  drm_amdgpu_gem_op op{};
  op.handle = create.out.handle;
  op.op = AMDGPU_GEM_OP_GET_GEM_CREATE_INFO;
  op.value = reinterpret_cast<uint64_t>(&exported_info);
  ASSERT_EQ(ioctl(exporter, DRM_IOCTL_AMDGPU_GEM_OP, &op), 0);
  uint32_t imported = 0;
  auto capture = [&](bool wrap, bool low) {
    if (wrap) {
      rocjitsu::test::set_syscall_error(SYS_fgetxattr, EOPNOTSUPP);
      rocjitsu::test::set_syscall_error(SYS_fsetxattr, EOPNOTSUPP);
    }
    drm_prime_handle prime{};
    prime.handle = create.out.handle;
    prime.flags = DRM_CLOEXEC;
    const char *forced = getenv("RJ_TEST_FORCE_TOKEN_BACKING");
    const bool sysv = forced && std::strcmp(forced, "1") == 0;
#ifndef RJ_TEST_UBSAN_VPTR
    if (sysv && low && !wrap) {
      const int in = dup(STDIN_FILENO), out = dup(STDOUT_FILENO);
      const int spare = dup(in);
      ASSERT_GE(spare, 3);
      EXPECT_EQ(close(spare), 0);
      rlimit original{};
      ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &original), 0);
      const rlimit limit{static_cast<rlim_t>(spare + 1), original.rlim_max};
      EXPECT_EQ(close(STDIN_FILENO), 0);
      EXPECT_EQ(close(STDOUT_FILENO), 0);
      EXPECT_EQ(setrlimit(RLIMIT_NOFILE, &limit), 0);
      const int rc = ioctl(exporter, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime);
      EXPECT_EQ(setrlimit(RLIMIT_NOFILE, &original), 0);
      if (!rc)
        prime.fd = fcntl(prime.fd, F_DUPFD_CLOEXEC, 3);
      EXPECT_EQ(dup2(in, STDIN_FILENO), STDIN_FILENO);
      EXPECT_EQ(dup2(out, STDOUT_FILENO), STDOUT_FILENO);
      EXPECT_EQ(close(in), 0);
      EXPECT_EQ(close(out), 0);
      EXPECT_EQ(rc, 0);
      if (rc) {
        ASSERT_EQ(ioctl(exporter, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime), 0);
      }
    } else
#else
    (void)sysv;
#endif
    {
      ASSERT_EQ(ioctl(exporter, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime), 0);
    }
    ASSERT_EQ(fcntl(prime.fd, F_GETFL) & O_ACCMODE, O_RDONLY);
    if (low && wrap) {
      ASSERT_EQ(gem_close(exporter, create.out.handle), 0);
    }
    {
#ifndef RJ_TEST_UBSAN_VPTR
      // A wrapped file also needs to re-export its policy. Reserve
      // three slots for that case and two for a file or System V token.
      struct stat native {};
      ASSERT_EQ(syscall(SYS_fstat, prime.fd, &native), 0);
      rlimit original{};
      ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &original), 0);
      const int saved = dup(STDIN_FILENO);
      ASSERT_GE(saved, 3);
      std::vector<int> slots(S_ISSOCK(native.st_mode) && !sysv ? 3 : 2);
      for (int &fd : slots) {
        fd = dup(prime.fd);
        ASSERT_GE(fd, 3);
      }
      for (int fd : slots)
        EXPECT_EQ(close(fd), 0);
      RestoreLimit restore{original};
      const rlimit limit{static_cast<rlim_t>(slots.back() + (low ? 0 : 1)), original.rlim_max};
      if (low) {
        EXPECT_EQ(close(STDIN_FILENO), 0);
      }
      ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limit), 0);
      const bool ok = prime_import(importer, prime.fd, &imported);
      if (ok && low) {
        if (sysv)
          rocjitsu::test::set_syscall_error(SYS_close_range, EPERM);
        // With the limit still in force, the new private handle can
        // write the shared BO. The public descriptor remains read-only.
        drm_amdgpu_gem_mmap target{};
        target.in.handle = imported;
        EXPECT_EQ(ioctl(importer, DRM_IOCTL_AMDGPU_GEM_MMAP, &target), 0);
        auto *view = mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, importer,
                          static_cast<off_t>(target.out.addr_ptr));
        EXPECT_NE(view, MAP_FAILED);
        if (view != MAP_FAILED) {
          static_cast<uint32_t *>(view)[0] = wrap ? 17 : 23;
          EXPECT_EQ(static_cast<uint32_t *>(source)[0], wrap ? 17u : 23u);
          EXPECT_EQ(munmap(view, 8192), 0);
        }
        EXPECT_EQ(mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, prime.fd, 0), MAP_FAILED);
        EXPECT_EQ(errno, EACCES);
      }
      if (low) {
        EXPECT_EQ(fcntl(STDIN_FILENO, F_GETFD), -1);
        EXPECT_EQ(dup2(saved, STDIN_FILENO), STDIN_FILENO);
      }
      EXPECT_EQ(close(saved), 0);
      ASSERT_TRUE(ok);
#else
      (void)low;
      ASSERT_TRUE(prime_import(importer, prime.fd, &imported));
#endif
    }
    EXPECT_EQ(fcntl(prime.fd, F_GETFL) & O_ACCMODE, O_RDONLY);
    EXPECT_EQ(close(prime.fd), 0);
  };
  for (bool wrap : {false, true}) {
    for (bool low : {false, true}) {
      if (imported) {
        EXPECT_EQ(gem_close(importer, imported), 0);
        imported = 0;
      }
      std::jthread([&] { capture(wrap, low); }).join();
      ASSERT_NE(imported, 0u);
    }
  }

  drm_amdgpu_gem_metadata query{};
  query.handle = imported;
  query.op = AMDGPU_GEM_METADATA_OP_GET_METADATA;
  ASSERT_EQ(ioctl(importer, DRM_IOCTL_AMDGPU_GEM_METADATA, &query), 0);
  EXPECT_EQ(query.data.tiling_info, 0x11u);
  EXPECT_EQ(query.data.data_size_bytes, sizeof(uint32_t));
  EXPECT_EQ(query.data.data[0], 0xA1B2C3D4u);

  op.handle = imported;
  op.value = reinterpret_cast<uint64_t>(&imported_info);
  ASSERT_EQ(ioctl(importer, DRM_IOCTL_AMDGPU_GEM_OP, &op), 0);
  EXPECT_EQ(exported_info.bo_size, 8192u);
  EXPECT_EQ(imported_info.bo_size, exported_info.bo_size);
  EXPECT_EQ(imported_info.domains, exported_info.domains);

  drm_amdgpu_gem_mmap imported_offset{};
  imported_offset.in.handle = imported;
  ASSERT_EQ(ioctl(importer, DRM_IOCTL_AMDGPU_GEM_MMAP, &imported_offset), 0);
  EXPECT_NE(imported_offset.out.addr_ptr, 0u);
  void *view = mmap(nullptr, 8192, PROT_READ, MAP_SHARED, importer,
                    static_cast<off_t>(imported_offset.out.addr_ptr));
  ASSERT_NE(view, MAP_FAILED);
  EXPECT_EQ(static_cast<const uint32_t *>(view)[1025], 0x5EED5EEDu);

  EXPECT_EQ(munmap(view, 8192), 0);
  EXPECT_EQ(munmap(source, 8192), 0);
  EXPECT_EQ(close(importer), 0);
  EXPECT_EQ(close(exporter), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, PrimeImportKeepsTheBoStateAfterTheHandleCloses) {
  const struct {
    const char *name;
    int (*duplicate)(int);
  } cases[] = {
      {"original fd", [](int fd) { return fd; }},
      {"dup", [](int fd) { return dup(fd); }},
      {"dup2", [](int fd) { return dup2(fd, 900); }},
      {"dup3", [](int fd) { return dup3(fd, 901, O_CLOEXEC); }},
      {"F_DUPFD", [](int fd) { return fcntl(fd, F_DUPFD, 902); }},
      {"F_DUPFD_CLOEXEC", [](int fd) { return fcntl(fd, F_DUPFD_CLOEXEC, 903); }},
  };
  for (const auto &test_case : cases) {
    SCOPED_TRACE(test_case.name);
    check_prime_import_keeps_the_bo_state(test_case.duplicate);
  }
}

namespace {

#if defined(__SANITIZE_THREAD__)
#define RJ_TEST_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define RJ_TEST_TSAN 1
#endif
#endif

#ifdef RJ_TEST_TSAN
extern "C" {
void AnnotateIgnoreReadsBegin(const char *file, int line);
void AnnotateIgnoreReadsEnd(const char *file, int line);
void AnnotateIgnoreWritesBegin(const char *file, int line);
void AnnotateIgnoreWritesEnd(const char *file, int line);
}
#endif

// Scopes the deliberate dup/close race on one descriptor number. The kernel
// serializes the two on its descriptor table, so the race is the scenario under test,
// not a defect; ThreadSanitizer would otherwise report it as a race on the fd itself.
class IgnoreFdRace {
public:
  IgnoreFdRace(const IgnoreFdRace &) = delete;
  IgnoreFdRace &operator=(const IgnoreFdRace &) = delete;
#ifdef RJ_TEST_TSAN
  IgnoreFdRace() {
    AnnotateIgnoreReadsBegin(__FILE__, __LINE__);
    AnnotateIgnoreWritesBegin(__FILE__, __LINE__);
  }
  ~IgnoreFdRace() {
    AnnotateIgnoreWritesEnd(__FILE__, __LINE__);
    AnnotateIgnoreReadsEnd(__FILE__, __LINE__);
  }
#else
  IgnoreFdRace() = default;
  ~IgnoreFdRace() = default;
#endif
};

} // namespace

// A dup racing the close of the export fd either fails or returns a descriptor that
// still carries the BO state: the record follows the kernel descriptor, so neither
// operation may slip between the other's table update and its syscall.
//
// Once the close wins, another thread of the process can open a file under the freed
// number before the dup looks it up, and the dup then copies that file. A copy that is
// not the exported buffer says nothing about the BO state and is not counted.
TEST(InterposerDrmTest, DupRacingTheCloseOfAPrimeExportKeepsTheBoState) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  int exporter = open_drm_render();
  ASSERT_GE(exporter, 0);
  int importer = open_drm_render();
  ASSERT_GE(importer, 0);
  constexpr int kAttempts = 3000;
  int duplicated = 0;
  int foreign = 0;
  int lost = 0;
  for (int attempt = 0; attempt < kAttempts; ++attempt) {
    drm_amdgpu_gem_create create{};
    create.in.bo_size = 4096;
    create.in.alignment = 65536;
    create.in.domains = AMDGPU_GEM_DOMAIN_CPU;
    ASSERT_EQ(ioctl(exporter, DRM_IOCTL_AMDGPU_GEM_CREATE, &create), 0);
    drm_amdgpu_gem_metadata store{};
    store.handle = create.out.handle;
    store.op = AMDGPU_GEM_METADATA_OP_SET_METADATA;
    store.data.tiling_info = 0x11;
    store.data.data_size_bytes = sizeof(uint32_t);
    store.data.data[0] = 0xA1B2C3D4u;
    ASSERT_EQ(ioctl(exporter, DRM_IOCTL_AMDGPU_GEM_METADATA, &store), 0);
    drm_prime_handle prime{};
    prime.handle = create.out.handle;
    prime.flags = DRM_CLOEXEC;
    ASSERT_EQ(ioctl(exporter, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime), 0);
    ASSERT_EQ(gem_close(exporter, create.out.handle), 0);
    struct stat exported {};
    ASSERT_EQ(fstat(prime.fd, &exported), 0);

    std::barrier start(2);
    int copy = -1;
    // The last arrival can consistently leave the barrier first (especially
    // on a single CPU). Alternate roles so both orderings get exercised.
    auto race = [&](bool duplicate) {
      [[maybe_unused]] IgnoreFdRace ignore;
      start.arrive_and_wait();
      if (duplicate) {
        copy = dup(prime.fd);
      } else {
        close(prime.fd);
      }
    };
    const bool worker_duplicates = attempt % 2 == 0;
    std::thread worker(race, worker_duplicates);
    race(!worker_duplicates);
    worker.join();
    if (copy < 0) {
      continue;
    }
    struct stat copied {};
    if (fstat(copy, &copied) != 0 || copied.st_dev != exported.st_dev ||
        copied.st_ino != exported.st_ino) {
      ++foreign;
      EXPECT_EQ(close(copy), 0);
      continue;
    }
    ++duplicated;
    uint32_t imported = 0;
    ASSERT_TRUE(prime_import(importer, copy, &imported));
    drm_amdgpu_gem_metadata query{};
    query.handle = imported;
    query.op = AMDGPU_GEM_METADATA_OP_GET_METADATA;
    ASSERT_EQ(ioctl(importer, DRM_IOCTL_AMDGPU_GEM_METADATA, &query), 0);
    if (query.data.data_size_bytes != sizeof(uint32_t) || query.data.tiling_info != 0x11u) {
      ++lost;
    }
    EXPECT_EQ(gem_close(importer, imported), 0);
    EXPECT_EQ(close(copy), 0);
  }
  EXPECT_GT(duplicated, 0);
  EXPECT_EQ(lost, 0) << lost << " of " << duplicated << " duplicates lost the BO state (" << foreign
                     << " copies were of another file)";
  EXPECT_EQ(close(importer), 0);
  EXPECT_EQ(close(exporter), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, DmabufExportKeepsAReservedCpuMapping) {
  check_dmabuf_export_keeps_cpu_mapping(true);
}

TEST(InterposerDrmTest, DmabufExportKeepsADriverCpuMapping) {
  check_dmabuf_export_keeps_cpu_mapping(false);
}

// An IPC export is not a snapshot: the importer's allocation and the exporter's
// pages are the same memory, whichever side stores.
TEST(InterposerDrmTest, IpcImportSharesThePagesOfTheExportedAllocation) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));
  constexpr size_t kBytes = 4096;
  void *reserved =
      mmap(nullptr, kBytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  ASSERT_NE(reserved, MAP_FAILED);
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = reinterpret_cast<uint64_t>(reserved);
  allocation.size = kBytes;
  allocation.gpu_id = gpu_id;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                     KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  void *mapping = mmap(reserved, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, kfd,
                       static_cast<off_t>(allocation.mmap_offset));
  ASSERT_NE(mapping, MAP_FAILED);
  auto *words = static_cast<volatile uint32_t *>(mapping);
  words[0] = 0x1111u;

  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = gpu_id;
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::memcpy(imported.share_handle, exported.share_handle, sizeof(imported.share_handle));
  imported.gpu_id = gpu_id;
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  EXPECT_NE(imported.handle, allocation.handle);

  kfd_ioctl_export_dmabuf_args view_fd{};
  view_fd.handle = imported.handle;
  view_fd.flags = O_CLOEXEC;
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &view_fd), 0);
  const int dmabuf = static_cast<int>(view_fd.dmabuf_fd);
  void *view = mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED, dmabuf, 0);
  ASSERT_NE(view, MAP_FAILED);
  auto *view_words = static_cast<volatile uint32_t *>(view);
  EXPECT_EQ(view_words[0], 0x1111u);

  // A store through the exporter's pointer after the import reaches the importer.
  words[0] = 0x2222u;
  EXPECT_EQ(view_words[0], 0x2222u);
  // A store through the importer's view reaches the exporter's pointer.
  view_words[1] = 0x3333u;
  EXPECT_EQ(words[1], 0x3333u);

  EXPECT_EQ(munmap(view, kBytes), 0);
  EXPECT_EQ(close(dmabuf), 0);
  kfd_ioctl_free_memory_of_gpu_args free_args{};
  free_args.handle = imported.handle;
  EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args), 0);
  EXPECT_EQ(munmap(mapping, kBytes), 0);
  free_args.handle = allocation.handle;
  EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, KfdBufferKeepsItsMetadataAfterEveryHandleCloses) {
  rocjitsu::test::close_inherited_test_log();
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));
  constexpr size_t kBytes = 4096;
  void *reserved =
      mmap(nullptr, kBytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  ASSERT_NE(reserved, MAP_FAILED);
  for (bool early : {false, true}) {
    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    allocation.va_addr = reinterpret_cast<uint64_t>(reserved);
    allocation.size = kBytes;
    allocation.gpu_id = gpu_id;
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                       KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);

    // ROCr tags a BO through one handle and checks the tag on a later import.
    kfd_ioctl_export_dmabuf_args exported{};
    exported.handle = allocation.handle;
    exported.flags = O_CLOEXEC;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &exported), 0);
    kfd_ioctl_export_dmabuf_args again{};
    again.handle = allocation.handle;
    again.flags = O_CLOEXEC;
    if (early) {
      struct stat native {};
      ASSERT_EQ(syscall(SYS_fstat, exported.dmabuf_fd, &native), 0);
      if (S_ISREG(native.st_mode)) {
        // Force the keeper to wrap a real file. A fork child must not
        // enter the inherited registry to query seals or map that file.
        std::jthread([&] {
          rocjitsu::test::set_syscall_error(SYS_fgetxattr, EOPNOTSUPP);
          rocjitsu::test::set_syscall_error(SYS_fsetxattr, EOPNOTSUPP);
          ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &again), 0);
        }).join();
        ASSERT_EQ(syscall(SYS_fstat, again.dmabuf_fd, &native), 0);
        ASSERT_TRUE(S_ISSOCK(native.st_mode));
#ifndef RJ_TEST_UBSAN_VPTR
        uint32_t handle = 0;
        ASSERT_TRUE(prime_import(drm, static_cast<int>(again.dmabuf_fd), &handle));
        drm_amdgpu_gem_mmap gem{};
        gem.in.handle = handle;
        ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_MMAP, &gem), 0);
        // A wrapped export needs a reply socket pair to reopen the
        // actual file. Leave two high slots and no private pin at 0.
        const int input = dup(STDIN_FILENO), one = dup(input), two = dup(input);
        ASSERT_GE(input, 3);
        ASSERT_GT(two, one);
        EXPECT_EQ(close(one), 0);
        EXPECT_EQ(close(two), 0);
        EXPECT_EQ(close(STDIN_FILENO), 0);
        {
          rlimit limit{};
          ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &limit), 0);
          RestoreLimit restore{limit};
          limit.rlim_cur = static_cast<rlim_t>(two + 1);
          EXPECT_EQ(setrlimit(RLIMIT_NOFILE, &limit), 0);
          const int fd = static_cast<int>(again.dmabuf_fd);
          for (bool render : {false, true}) {
            const int source = render ? drm : fd;
            const auto offset = render ? gem.out.addr_ptr : 0;
            void *view = mmap(nullptr, kBytes, PROT_READ, MAP_SHARED, source, offset);
            EXPECT_NE(view, MAP_FAILED);
            if (view != MAP_FAILED) {
              EXPECT_EQ(mmap(view, kBytes, PROT_READ, MAP_SHARED | MAP_FIXED, source, offset),
                        view);
              EXPECT_EQ(munmap(view, kBytes), 0);
            }
          }
          EXPECT_EQ(fcntl(STDIN_FILENO, F_GETFD), -1);
          EXPECT_EQ(errno, EBADF);
        }
        EXPECT_EQ(dup2(input, STDIN_FILENO), STDIN_FILENO);
        EXPECT_EQ(close(input), 0);
        EXPECT_EQ(gem_close(drm, handle), 0);
#endif
        const pid_t child = fork();
        ASSERT_GE(child, 0);
        if (child == 0) {
          const int fd = static_cast<int>(again.dmabuf_fd);
          const bool okay =
              fcntl(fd, F_GETFL) >= 0 && fcntl(fd, F_GET_SEALS) == -1 && errno == EPERM &&
              mmap(nullptr, kBytes, PROT_READ, MAP_SHARED, fd, 0) == MAP_FAILED && errno == EPERM;
          _exit(okay ? 0 : 1);
        }
        int status = 0;
        ASSERT_EQ(waitpid(child, &status, 0), child);
        EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
      } else {
        ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &again), 0);
      }
    }
    uint32_t tagged = 0;
    ASSERT_TRUE(prime_import(drm, static_cast<int>(exported.dmabuf_fd), &tagged));
    drm_amdgpu_gem_metadata store{};
    store.handle = tagged;
    store.op = AMDGPU_GEM_METADATA_OP_SET_METADATA;
    store.data.data_size_bytes = sizeof(uint32_t);
    store.data.data[0] = 0x6D82u;
    ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_METADATA, &store), 0);
    ASSERT_EQ(gem_close(drm, tagged), 0);
    ASSERT_EQ(close(static_cast<int>(exported.dmabuf_fd)), 0);

    if (!early) {
      // Missing statx at publication must not discard the file identity.
      std::jthread([&] {
        rocjitsu::test::set_syscall_error(SYS_statx, EIO);
        ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &again), 0);
      }).join();
    }
    const int alias = dup(again.dmabuf_fd);
    ASSERT_GE(alias, 0);
    ASSERT_EQ(close(again.dmabuf_fd), 0);
    kfd_ioctl_free_memory_of_gpu_args free_args{};
    free_args.handle = allocation.handle;
    EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args), 0);
    uint32_t attached = 0;
    ASSERT_TRUE(prime_import(drm, alias, &attached));
    drm_amdgpu_gem_metadata query{};
    query.handle = attached;
    query.op = AMDGPU_GEM_METADATA_OP_GET_METADATA;
    ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_METADATA, &query), 0);
    EXPECT_EQ(query.data.data_size_bytes, sizeof(uint32_t));
    EXPECT_EQ(query.data.data[0], 0x6D82u);

    EXPECT_EQ(gem_close(drm, attached), 0);
    EXPECT_EQ(close(alias), 0);
  }
  EXPECT_EQ(munmap(reserved, kBytes), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

// Closing the descriptors of a KFD export behind the interposer's back leaves its
// record on a number the kernel then hands to another file. Closing that file must
// still release what it is: the DRM tracking of a render fd, in particular, cannot
// outlive it and classify the next file on the number.
TEST(InterposerDrmTest, CloseRangeOfAKfdExportLeavesTheRecycledDescriptorOrdinary) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  KfdExport buffer;
  ASSERT_TRUE(buffer.create(kfd, kPublicVram));
  const int number = buffer.dmabuf;
  ASSERT_EQ(
      syscall(SYS_close_range, static_cast<unsigned>(number), static_cast<unsigned>(number), 0u),
      0);
  const int render = open_drm_render();
  ASSERT_EQ(render, number);
  ASSERT_EQ(close(render), 0);
  expect_plain_dev_null_on(number);
  buffer.release();
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, PrimeImportRejectsADescriptorThatIsNotADmabuf) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  int importer = open_drm_render();
  ASSERT_GE(importer, 0);
  int render = open_drm_render();
  ASSERT_GE(render, 0);
  uint32_t handle = 0;
  errno = 0;
  EXPECT_FALSE(prime_import(importer, render, &handle));
  EXPECT_EQ(errno, EINVAL);
  ASSERT_EQ(close(render), 0);
  expect_plain_dev_null_on(render);
  EXPECT_EQ(close(importer), 0);
  EXPECT_EQ(close(kfd), 0);
}

// Device pages are captured by ROCr's GPU core policy, while ordinary host
// mappings remain eligible for the host core. Check descriptor aliases and both
// libc entry points because libdrm calls mmap64 even on a 64-bit host.
TEST(InterposerDrmTest, DeviceMappingsFollowGpuCoreDumpPolicyAcrossDescriptorAliases) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  KfdExport buffer;
  ASSERT_TRUE(buffer.create(kfd, kPublicVram));
  int alias = dup(buffer.dmabuf);
  ASSERT_GE(alias, 0);
  ASSERT_EQ(close(buffer.dmabuf), 0);
  buffer.dmabuf = -1;

  for (bool large_file : {false, true}) {
    void *mapped = large_file ? mmap64(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, alias, 0)
                              : mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, alias, 0);
    ASSERT_NE(mapped, MAP_FAILED);
    EXPECT_NE(mapping_dump_flags(mapped).find(" dd "), std::string::npos);
    std::ifstream maps("/proc/self/maps");
    std::string line;
    bool found = false;
    while (std::getline(maps, line)) {
      unsigned long begin = 0, end = 0;
      if (std::sscanf(line.c_str(), "%lx-%lx", &begin, &end) == 2 &&
          reinterpret_cast<uintptr_t>(mapped) >= begin &&
          reinterpret_cast<uintptr_t>(mapped) < end) {
        EXPECT_NE(line.find("/dev/dri/renderD"), std::string::npos);
        found = true;
      }
    }
    EXPECT_TRUE(found);
    ASSERT_EQ(munmap(mapped, 4096), 0);
  }
  int ordinary = make_sized_memfd(4096);
  ASSERT_GE(ordinary, 0);
  void *host = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, ordinary, 0);
  ASSERT_NE(host, MAP_FAILED);
  EXPECT_FALSE(mapping_dump_flags(host).empty());
  EXPECT_EQ(mapping_dump_flags(host).find(" dd "), std::string::npos);
  EXPECT_EQ(munmap(host, 4096), 0);
  EXPECT_EQ(close(ordinary), 0);
  EXPECT_EQ(close(alias), 0);
  buffer.release();
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, DeviceViewRetainsDumpIdentityAfterReleaseAndMove) {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  KfdExport buffer;
  ASSERT_TRUE(buffer.create(kfd, kPublicVram));
  void *mapped = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, buffer.dmabuf, 0);
  ASSERT_NE(mapped, MAP_FAILED);
  *static_cast<uint32_t *>(mapped) = 0x12345678;
  ASSERT_EQ(close(buffer.dmabuf), 0);
  buffer.dmabuf = -1;
  buffer.release();
  ASSERT_EQ(close(kfd), 0);
  void *target = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(target, MAP_FAILED);
  ASSERT_EQ(mremap(mapped, 4096, 4096, MREMAP_MAYMOVE | MREMAP_FIXED, target), target);
  EXPECT_EQ(*static_cast<uint32_t *>(target), 0x12345678u);
  // The token variant also exercises proc snapshots when memfd_create is unavailable.
  const char *token = std::getenv("RJ_TEST_FORCE_TOKEN_BACKING");
  if (token && std::strcmp(token, "1") == 0) {
    rocjitsu::test::set_syscall_error(SYS_memfd_create, ENOSYS);
  }
  for (const char *path : {"/proc/self/maps", "/proc/self/smaps"}) {
    std::ifstream maps(path);
    std::string line;
    bool found = false;
    while (std::getline(maps, line)) {
      unsigned long begin = 0, end = 0;
      if (std::sscanf(line.c_str(), "%lx-%lx", &begin, &end) == 2 &&
          reinterpret_cast<uintptr_t>(target) >= begin &&
          reinterpret_cast<uintptr_t>(target) < end) {
        EXPECT_NE(line.find("/dev/dri/renderD"), std::string::npos);
        found = true;
      }
    }
    EXPECT_TRUE(found);
  }
  EXPECT_NE(mapping_dump_flags(target).find(" dd "), std::string::npos);
  EXPECT_EQ(munmap(target, 4096), 0);
}

TEST(InterposerDrmTest, GemMappingsFollowGpuCoreDumpPolicy) {
  constexpr rlim_t kTestNofileLimit = 8192;
  struct rlimit limit {};
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &limit), 0);
  if (limit.rlim_max < kTestNofileLimit) {
    GTEST_SKIP() << "the driver backing descriptor range is unavailable";
  }
  RestoreLimit restore{limit};
  limit.rlim_cur = std::max(limit.rlim_cur, kTestNofileLimit);
  ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limit), 0);

  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  KfdExport buffer;
  ASSERT_TRUE(buffer.create(kfd, kPublicVram));
  const int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  drm_prime_handle imported{};
  imported.fd = buffer.dmabuf;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_PRIME_FD_TO_HANDLE, &imported), 0);
  drm_amdgpu_gem_mmap offset{};
  offset.in.handle = imported.handle;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_MMAP, &offset), 0);
  for (bool large_file : {false, true}) {
    void *mapped = large_file ? mmap64(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, drm,
                                       static_cast<off64_t>(offset.out.addr_ptr))
                              : mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, drm,
                                     static_cast<off_t>(offset.out.addr_ptr));
    ASSERT_NE(mapped, MAP_FAILED);
    EXPECT_NE(mapping_dump_flags(mapped).find(" dd "), std::string::npos);
    EXPECT_EQ(munmap(mapped, 4096), 0);
  }
  drm_gem_close close_bo{};
  close_bo.handle = imported.handle;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_GEM_CLOSE, &close_bo), 0);
  EXPECT_EQ(close(drm), 0);
  buffer.release();
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, MappingStillSucceedsAtTheDescriptorLimit) {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  const int file = make_sized_memfd(4096);
  ASSERT_GE(file, 0);
  const uint32_t marker = 0x12345678;
  ASSERT_EQ(pwrite(file, &marker, sizeof(marker), 0), static_cast<ssize_t>(sizeof(marker)));
  DescriptorLimitGuard guard;
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &guard.original), 0);
  rlimit bounded = guard.original;
  bounded.rlim_cur = std::min<rlim_t>(bounded.rlim_cur, 64);
  ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &bounded), 0);
  for (;;) {
    const int extra = static_cast<int>(syscall(SYS_dup, file));
    if (extra < 0) {
      break;
    }
    guard.descriptors.push_back(extra);
  }
  ASSERT_EQ(errno, EMFILE);
  void *mapped = mmap(nullptr, 4096, PROT_READ, MAP_SHARED, file, 0);
  ASSERT_NE(mapped, MAP_FAILED);
  EXPECT_EQ(*static_cast<const uint32_t *>(mapped), marker);
  EXPECT_EQ(munmap(mapped, 4096), 0);
  EXPECT_EQ(close(file), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, DumpPolicyRetainsTheMappedFileAcrossDescriptorReuse) {
  auto arm =
      reinterpret_cast<void (*)(int, int)>(dlsym(RTLD_DEFAULT, "rj_test_swap_fd_after_mmap"));
  auto swapped = reinterpret_cast<bool (*)()>(dlsym(RTLD_DEFAULT, "rj_test_mmap_swapped_fd"));
  ASSERT_NE(arm, nullptr);
  ASSERT_NE(swapped, nullptr);
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  KfdExport device;
  ASSERT_TRUE(device.create(kfd, kPublicVram));
  const int host = make_sized_memfd(4096);
  ASSERT_GE(host, 0);
  for (const bool map_device : {false, true}) {
    for (const bool large_file : {false, true}) {
      SCOPED_TRACE(map_device);
      SCOPED_TRACE(large_file);
      const int original = dup(map_device ? device.dmabuf : host);
      ASSERT_GE(original, 0);
      arm(original, map_device ? host : device.dmabuf);
      void *mapped = large_file ? mmap64(nullptr, 4096, PROT_READ, MAP_SHARED, original, 0)
                                : mmap(nullptr, 4096, PROT_READ, MAP_SHARED, original, 0);
      ASSERT_NE(mapped, MAP_FAILED);
      EXPECT_TRUE(swapped());
      std::ifstream smaps("/proc/self/smaps");
      std::string line;
      bool selected = false, found = false;
      while (std::getline(smaps, line)) {
        unsigned long begin = 0, end = 0;
        if (std::sscanf(line.c_str(), "%lx-%lx", &begin, &end) == 2) {
          selected = reinterpret_cast<uintptr_t>(mapped) >= begin &&
                     reinterpret_cast<uintptr_t>(mapped) < end;
        }
        if (selected && line.starts_with("VmFlags:")) {
          EXPECT_EQ((line + " ").find(" dd ") != std::string::npos, map_device);
          found = true;
          break;
        }
      }
      EXPECT_TRUE(found);
      EXPECT_EQ(munmap(mapped, 4096), 0);
      EXPECT_EQ(close(original), 0);
    }
  }
  EXPECT_EQ(close(host), 0);
  device.release();
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, KfdExportFlagsSurviveDuplicationBeforeThePrimeImport) {
  const struct {
    const char *name;
    int (*duplicate)(int);
  } cases[] = {
      {"original fd", [](int fd) { return fd; }},
      {"dup", [](int fd) { return dup(fd); }},
      {"dup2", [](int fd) { return dup2(fd, 900); }},
      {"dup3", [](int fd) { return dup3(fd, 901, O_CLOEXEC); }},
      {"F_DUPFD_CLOEXEC", [](int fd) { return fcntl(fd, F_DUPFD_CLOEXEC, 903); }},
  };
  for (const auto &test_case : cases) {
    for (const bool close_original : {true, false}) {
      SCOPED_TRACE(std::string(test_case.name) +
                   (close_original ? ", original closed" : ", original open"));
      check_kfd_export_flags_survive_duplication(test_case.duplicate, close_original);
    }
  }
}

static void check_kfd_export_metadata(FdHook hook, bool reopen = false) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));
  constexpr size_t kBytes = 4096;
  void *reserved =
      mmap(nullptr, kBytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  ASSERT_NE(reserved, MAP_FAILED);
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = reinterpret_cast<uint64_t>(reserved);
  allocation.size = kBytes;
  allocation.gpu_id = gpu_id;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                     KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);

  kfd_ioctl_export_dmabuf_args exported{};
  exported.handle = allocation.handle;
  exported.flags = O_CLOEXEC;
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &exported), 0);
  int dmabuf = static_cast<int>(exported.dmabuf_fd);
  if (hook) {
    const auto on_stat =
        reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_stat"));
    ASSERT_NE(on_stat, nullptr);
    const int alias = dup(dmabuf);
    ASSERT_GE(alias, 0);
    on_stat([](int fd, void *arg) { EXPECT_EQ(dup2(*static_cast<int *>(arg), fd), fd); }, &drm);
    struct stat info {};
    ASSERT_EQ(fstat(alias, &info), 0);
    EXPECT_TRUE(S_ISCHR(info.st_mode) || (S_ISREG(info.st_mode) && info.st_size == kBytes));
    EXPECT_EQ(close(alias), 0);
  }
  auto tag = [&] {
    uint32_t tagged = 0;
    ASSERT_TRUE(prime_import(drm, dmabuf, &tagged));
    drm_amdgpu_gem_metadata store{};
    store.handle = tagged;
    store.op = AMDGPU_GEM_METADATA_OP_SET_METADATA;
    store.data.data_size_bytes = sizeof(uint32_t);
    store.data.data[0] = 0x6D82u;
    ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_METADATA, &store), 0);
    // The dma-buf outlives both the GEM handle and the KFD allocation.
    ASSERT_EQ(gem_close(drm, tagged), 0);
    kfd_ioctl_free_memory_of_gpu_args free_args{};
    free_args.handle = allocation.handle;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args), 0);
  };
  if (hook) {
    // First import attaches BO metadata to the source after the fixed
    // duplicate has captured its flags-only KFD export record.
    const int target = open("/dev/null", O_RDONLY);
    ASSERT_GE(target, 0);
    auto after_swap = [&] {
      // Only the in-flight dup owns the first export when the second one
      // looks up the BO. Its tag must survive closing both source files.
      auto *stream = fdopen(dmabuf, "r");
      ASSERT_NE(stream, nullptr);
      ASSERT_EQ(fclose(stream), 0);
      ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &exported), 0);
      dmabuf = static_cast<int>(exported.dmabuf_fd);
      tag();
      stream = fdopen(dmabuf, "r");
      ASSERT_NE(stream, nullptr);
      ASSERT_EQ(fclose(stream), 0);
    };
    auto before_swap = [&] {
      if (reopen) {
        hook([](int, void *arg) { (*static_cast<decltype(after_swap) *>(arg))(); }, &after_swap);
      } else {
        tag();
      }
    };
    hook([](int, void *arg) { (*static_cast<decltype(before_swap) *>(arg))(); }, &before_swap);
    ASSERT_EQ(dup2(dmabuf, target), target);
    if (!reopen) {
      ASSERT_EQ(close(dmabuf), 0);
    }
    dmabuf = target;
  } else {
    ASSERT_NO_FATAL_FAILURE(tag());
  }

  uint32_t attached = 0;
  ASSERT_TRUE(prime_import(drm, dmabuf, &attached));
  drm_amdgpu_gem_metadata query{};
  query.handle = attached;
  query.op = AMDGPU_GEM_METADATA_OP_GET_METADATA;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_METADATA, &query), 0);
  EXPECT_EQ(query.data.data_size_bytes, sizeof(uint32_t));
  EXPECT_EQ(query.data.data[0], 0x6D82u);

  EXPECT_EQ(gem_close(drm, attached), 0);
  EXPECT_EQ(close(dmabuf), 0);
  EXPECT_EQ(munmap(reserved, kBytes), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, KfdExportKeepsItsMetadataAfterTheAllocationIsFreed) {
  check_kfd_export_metadata(nullptr);
}

TEST(InterposerDupTest, FixedDupObservesFirstPrimeImportOfSource) {
  const auto hook = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  ASSERT_NE(hook, nullptr);
  check_kfd_export_metadata(hook);
  check_kfd_export_metadata(hook, true);
}

namespace {
class PausedIpcExport {
public:
  PausedIpcExport(int kfd, kfd_ioctl_ipc_export_handle_args &args)
      : thread_([this, kfd, &args] {
          random_pause = &pause_;
          result_ = ioctl(kfd, AMDKFD_IOC_IPC_EXPORT_HANDLE, &args);
          random_pause = nullptr;
          finished_.store(true);
        }) {}
  ~PausedIpcExport() { finish(); }
  PausedIpcExport(const PausedIpcExport &) = delete;
  PausedIpcExport &operator=(const PausedIpcExport &) = delete;
  bool wait_until_paused() {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!pause_.entered.load() && !finished_.load() &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    return pause_.entered.load();
  }
  int finish() {
    pause_.resume.store(true);
    if (thread_.joinable()) {
      thread_.join();
    }
    return result_;
  }

private:
  RandomPause pause_;
  std::atomic<bool> finished_{false};
  int result_ = -1;
  std::thread thread_;
};
} // namespace

static void check_kfd_import_metadata(bool with_gem) {
  enum class ImportPath { KfdDmabuf, IpcBeforeTag, IpcAfterTag, IpcDuringTag, GemDmabuf };
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));
  for (auto path : {ImportPath::KfdDmabuf, ImportPath::IpcBeforeTag, ImportPath::IpcAfterTag,
                    ImportPath::IpcDuringTag, ImportPath::GemDmabuf}) {
    SCOPED_TRACE(static_cast<int>(path));
    KfdExport source;
    if (path == ImportPath::GemDmabuf) {
      if (!with_gem) {
        continue;
      }
      drm_amdgpu_gem_create create{};
      create.in.bo_size = 4096;
      create.in.domains = AMDGPU_GEM_DOMAIN_VRAM;
      ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_CREATE, &create), 0);
      drm_prime_handle prime{};
      prime.handle = create.out.handle;
      prime.flags = DRM_CLOEXEC | DRM_RDWR;
      ASSERT_EQ(ioctl(drm, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime), 0);
      source.dmabuf = prime.fd;
    } else {
      ASSERT_TRUE(source.create(kfd, kPublicVram));
    }
    kfd_ioctl_ipc_export_handle_args ipc{};
    ipc.handle = source.handle;
    ipc.gpu_id = gpu_id;
    if (path == ImportPath::IpcBeforeTag) {
      ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_IPC_EXPORT_HANDLE, &ipc), 0);
    }
    std::unique_ptr<PausedIpcExport> concurrent_export;
    if (path == ImportPath::IpcDuringTag) {
      concurrent_export = std::make_unique<PausedIpcExport>(kfd, ipc);
      ASSERT_TRUE(concurrent_export->wait_until_paused());
    }
    uint32_t tagged = 0;
    ASSERT_TRUE(prime_import(drm, source.dmabuf, &tagged));
    drm_amdgpu_gem_metadata metadata{};
    metadata.handle = tagged;
    metadata.op = AMDGPU_GEM_METADATA_OP_SET_METADATA;
    metadata.data.tiling_info = 0x11;
    metadata.data.data_size_bytes = sizeof(uint32_t);
    metadata.data.data[0] = 0x6d82;
    ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_METADATA, &metadata), 0);
    if (path == ImportPath::IpcAfterTag) {
      ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_IPC_EXPORT_HANDLE, &ipc), 0);
    }
    if (concurrent_export) {
      ASSERT_EQ(concurrent_export->finish(), 0);
    }
    uint64_t surviving_handle = 0;
    if (path == ImportPath::IpcBeforeTag || path == ImportPath::IpcAfterTag ||
        path == ImportPath::IpcDuringTag) {
      kfd_ioctl_ipc_import_handle_args imported{};
      std::memcpy(imported.share_handle, ipc.share_handle, sizeof(ipc.share_handle));
      imported.gpu_id = gpu_id;
      ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
      surviving_handle = imported.handle;
    } else {
      kfd_ioctl_import_dmabuf_args imported{};
      imported.dmabuf_fd = source.dmabuf;
      imported.gpu_id = gpu_id;
      ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_IMPORT_DMABUF, &imported), 0);
      surviving_handle = imported.handle;
    }
    ASSERT_EQ(gem_close(drm, tagged), 0);
    ASSERT_EQ(close(source.dmabuf), 0);
    source.release();
    kfd_ioctl_export_dmabuf_args reexported{};
    reexported.handle = surviving_handle;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &reexported), 0);
    uint32_t attached = 0;
    ASSERT_TRUE(prime_import(drm, reexported.dmabuf_fd, &attached));
    drm_amdgpu_gem_metadata query{};
    query.handle = attached;
    query.op = AMDGPU_GEM_METADATA_OP_GET_METADATA;
    ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_METADATA, &query), 0);
    EXPECT_EQ(query.data.tiling_info, 0x11u);
    EXPECT_EQ(query.data.data_size_bytes, sizeof(uint32_t));
    EXPECT_EQ(query.data.data[0], 0x6d82u);
    EXPECT_EQ(gem_close(drm, attached), 0);
    EXPECT_EQ(close(reexported.dmabuf_fd), 0);
    kfd_ioctl_free_memory_of_gpu_args freed{};
    freed.handle = surviving_handle;
    EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  }
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, KfdImportsRetainMetadataAfterTheOriginalOwnerCloses) {
  check_kfd_import_metadata(true);
}

TEST(InterposerDrmTest, GuestKfdImportsRetainMetadata) {
  // The guest forwards KFD imports but does not implement GEM_CREATE.
  check_kfd_import_metadata(false);
}

TEST(InterposerDrmTest, DmabufExportLeavesPagesPastAPartialMapping) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));
  constexpr size_t kPage = 4096;
  auto *reserved = static_cast<uint8_t *>(
      mmap(nullptr, 2 * kPage, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
  ASSERT_NE(reserved, MAP_FAILED);
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = reinterpret_cast<uint64_t>(reserved);
  allocation.size = 2 * kPage;
  allocation.gpu_id = gpu_id;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                     KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  // The caller maps only the first page. The second page of the allocation's
  // VA holds an unrelated read-only mapping.
  ASSERT_EQ(mmap(reserved, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, kfd,
                 static_cast<off_t>(allocation.mmap_offset)),
            reserved);
  uint8_t *unrelated = reserved + kPage;
  ASSERT_EQ(mmap(unrelated, kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                 -1, 0),
            unrelated);
  std::memset(unrelated, 0x5a, kPage);
  ASSERT_EQ(mprotect(unrelated, kPage, PROT_READ), 0);
  reinterpret_cast<volatile uint32_t *>(reserved)[0] = 0x1111u;

  kfd_ioctl_export_dmabuf_args exported{};
  exported.handle = allocation.handle;
  exported.flags = O_CLOEXEC;
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &exported), 0);
  const int dmabuf = static_cast<int>(exported.dmabuf_fd);
  EXPECT_EQ(unrelated[0], 0x5a);
  EXPECT_EQ(unrelated[kPage - 1], 0x5a);
  void *view = mmap(nullptr, 2 * kPage, PROT_READ, MAP_SHARED, dmabuf, 0);
  ASSERT_NE(view, MAP_FAILED);
  EXPECT_EQ(static_cast<const uint32_t *>(view)[0], 0x1111u);

  EXPECT_EQ(munmap(view, 2 * kPage), 0);
  EXPECT_EQ(close(dmabuf), 0);
  EXPECT_EQ(munmap(reserved, kPage), 0);
  EXPECT_EQ(munmap(unrelated, kPage), 0);
  kfd_ioctl_free_memory_of_gpu_args free_args{};
  free_args.handle = allocation.handle;
  EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, DmabufExportKeepsStoresMadeDuringTheExport) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));
  constexpr size_t kBytes = size_t{64} << 20;
  constexpr size_t kWords = kBytes / sizeof(uint32_t);
  void *reserved =
      mmap(nullptr, kBytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  ASSERT_NE(reserved, MAP_FAILED);
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = reinterpret_cast<uint64_t>(reserved);
  allocation.size = kBytes;
  allocation.gpu_id = gpu_id;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                     KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  ASSERT_EQ(mmap(reserved, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, kfd,
                 static_cast<off_t>(allocation.mmap_offset)),
            reserved);
  auto *words = static_cast<volatile uint32_t *>(reserved);
  const auto expected = [](size_t i) { return static_cast<uint32_t>(i) + 1u; };

  // The writer stores each word once, so a store lost during the export is
  // never rewritten.
  std::atomic<bool> writing{false};
  std::thread writer([&] {
    for (size_t i = 0; i < kWords; ++i) {
      words[i] = expected(i);
      if (i == kWords / 8) {
        writing.store(true, std::memory_order_release);
      }
    }
  });
  while (!writing.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  kfd_ioctl_export_dmabuf_args exported{};
  exported.handle = allocation.handle;
  exported.flags = O_CLOEXEC;
  const int export_rc = ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &exported);
  writer.join();
  ASSERT_EQ(export_rc, 0);
  const int dmabuf = static_cast<int>(exported.dmabuf_fd);
  void *view = mmap(nullptr, kBytes, PROT_READ, MAP_SHARED, dmabuf, 0);
  ASSERT_NE(view, MAP_FAILED);
  const auto *exported_words = static_cast<const uint32_t *>(view);
  size_t stale_cpu = 0;
  size_t stale_dmabuf = 0;
  for (size_t i = 0; i < kWords; ++i) {
    stale_cpu += words[i] != expected(i);
    stale_dmabuf += exported_words[i] != expected(i);
  }
  EXPECT_EQ(stale_cpu, 0u);
  EXPECT_EQ(stale_dmabuf, 0u);

  EXPECT_EQ(munmap(view, kBytes), 0);
  EXPECT_EQ(close(dmabuf), 0);
  EXPECT_EQ(munmap(reserved, kBytes), 0);
  kfd_ioctl_free_memory_of_gpu_args free_args{};
  free_args.handle = allocation.handle;
  EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args), 0);
  EXPECT_EQ(close(kfd), 0);
}

// USERPTR retains the caller's live CPU/GPU alias; neither export may snapshot it.
TEST(InterposerDrmTest, UserptrDmabufAndIpcExportsFailWithoutChangingCallerMemory) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));
  constexpr size_t kBytes = 4096;
  auto *buffer = static_cast<uint32_t *>(
      mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(buffer, MAP_FAILED);
  buffer[0] = 0x1111u;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = reinterpret_cast<uint64_t>(buffer);
  allocation.size = kBytes;
  allocation.gpu_id = gpu_id;
  allocation.mmap_offset = allocation.va_addr;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);

  kfd_ioctl_export_dmabuf_args dmabuf{};
  dmabuf.handle = allocation.handle;
  dmabuf.flags = O_CLOEXEC;
  errno = 0;
  EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &dmabuf), -1);
  EXPECT_EQ(errno, EPERM);
  kfd_ioctl_ipc_export_handle_args ipc{};
  ipc.handle = allocation.handle;
  ipc.gpu_id = gpu_id;
  errno = 0;
  EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_IPC_EXPORT_HANDLE, &ipc), -1);
  EXPECT_EQ(errno, EPERM);

  EXPECT_EQ(buffer[0], 0x1111u);
  buffer[0] = 0x2222u;
  EXPECT_EQ(buffer[0], 0x2222u);

  kfd_ioctl_free_memory_of_gpu_args free_args{};
  free_args.handle = allocation.handle;
  EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args), 0);
  EXPECT_EQ(munmap(buffer, kBytes), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, PrimeHandleToFdReturnsTheBuffer) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));
  for (uint32_t flags :
       {0u, uint32_t{DRM_CLOEXEC}, uint32_t{DRM_RDWR}, uint32_t{DRM_CLOEXEC | DRM_RDWR}}) {
    SCOPED_TRACE(flags);
    // Use a fresh BO for each export mode; native PRIME may cache an export.
    drm_amdgpu_gem_create create{};
    create.in.bo_size = 4096;
    create.in.alignment = 4096;
    create.in.domains = AMDGPU_GEM_DOMAIN_VRAM;
    ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_CREATE, &create), 0);
    drm_prime_handle prime{};
    prime.handle = create.out.handle;
    prime.flags = flags;
    ASSERT_EQ(ioctl(drm, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime), 0);
    ASSERT_GE(prime.fd, 0);
    struct stat st {};
    ASSERT_EQ(fstat(prime.fd, &st), 0);
    EXPECT_EQ(st.st_size, 4096);
    EXPECT_EQ(fcntl(prime.fd, F_GETFL) & O_ACCMODE, (flags & DRM_RDWR) ? O_RDWR : O_RDONLY);
    EXPECT_EQ(fcntl(prime.fd, F_GETFD) & FD_CLOEXEC, (flags & DRM_CLOEXEC) ? FD_CLOEXEC : 0);
    void *read_view = mmap(nullptr, 4096, PROT_READ, MAP_SHARED, prime.fd, 0);
    ASSERT_NE(read_view, MAP_FAILED);
    EXPECT_EQ(munmap(read_view, 4096), 0);
    errno = 0;
    void *write_view = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, prime.fd, 0);
    if (flags & DRM_RDWR) {
      ASSERT_NE(write_view, MAP_FAILED);
      *static_cast<uint32_t *>(write_view) = 0x12345678;
      EXPECT_EQ(munmap(write_view, 4096), 0);
    } else {
      EXPECT_EQ(write_view, MAP_FAILED);
      EXPECT_EQ(errno, EACCES);
      if (write_view != MAP_FAILED) {
        munmap(write_view, 4096);
      }
    }
    // Importing the BO keeps GPU and DRM-file mappings usable even when the
    // public dma-buf view is read-only. Re-export retains the original mode.
    int importer = open_drm_render();
    ASSERT_GE(importer, 0);
    uint32_t imported = 0;
    std::optional<VacantOutput> vacant;
    if (flags == 0) {
      vacant.emplace();
      ASSERT_TRUE(vacant->prepare());
    }
    ASSERT_TRUE(prime_import(importer, prime.fd, &imported));
    drm_amdgpu_gem_va va{};
    va.handle = imported;
    va.operation = AMDGPU_VA_OP_MAP;
    va.va_address = 0x700000000ull;
    va.map_size = 4096;
    va.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
    ASSERT_EQ(ioctl(importer, DRM_AMDGPU_GEM_VA_request(), &va), 0);
    drm_amdgpu_gem_mmap offset{};
    offset.in.handle = imported;
    ASSERT_EQ(ioctl(importer, DRM_IOCTL_AMDGPU_GEM_MMAP, &offset), 0);
    void *imported_view = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, importer,
                               static_cast<off_t>(offset.out.addr_ptr));
    ASSERT_NE(imported_view, MAP_FAILED);
    *static_cast<uint32_t *>(imported_view) = 0x55667788;
    if (vacant) {
      EXPECT_EQ(fflush(nullptr), EOF);
      EXPECT_EQ(*static_cast<uint32_t *>(imported_view), 0x55667788u);
      vacant.reset();
    }
    EXPECT_EQ(munmap(imported_view, 4096), 0);
    for (auto [file, handle] : {std::pair{drm, create.out.handle}, std::pair{importer, imported}}) {
      drm_prime_handle again{};
      again.handle = handle;
      again.flags = DRM_CLOEXEC | ((flags & DRM_RDWR) ? 0 : DRM_RDWR);
      ASSERT_EQ(ioctl(file, DRM_IOCTL_PRIME_HANDLE_TO_FD, &again), 0);
      EXPECT_EQ(fcntl(again.fd, F_GETFL) & O_ACCMODE, (flags & DRM_RDWR) ? O_RDWR : O_RDONLY);
      EXPECT_EQ(close(again.fd), 0);
    }
    // The same read-only public file must also survive KFD IPC import.
    kfd_ioctl_import_dmabuf_args kfd_import{};
    kfd_import.dmabuf_fd = prime.fd;
    kfd_import.gpu_id = gpu_id;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_IMPORT_DMABUF, &kfd_import), 0);
    kfd_ioctl_ipc_export_handle_args ipc{};
    ipc.handle = kfd_import.handle;
    ipc.gpu_id = gpu_id;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_IPC_EXPORT_HANDLE, &ipc), 0);
    kfd_ioctl_ipc_import_handle_args ipc_import{};
    std::memcpy(ipc_import.share_handle, ipc.share_handle, sizeof(ipc.share_handle));
    ipc_import.gpu_id = gpu_id;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_IPC_IMPORT_HANDLE, &ipc_import), 0);
    void *ipc_view = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, kfd,
                          static_cast<off_t>(ipc_import.mmap_offset));
    ASSERT_NE(ipc_view, MAP_FAILED);
    EXPECT_EQ(*static_cast<uint32_t *>(ipc_view), 0x55667788u);
    *static_cast<uint32_t *>(ipc_view) = 0xaabbccdd;
    EXPECT_EQ(munmap(ipc_view, 4096), 0);
    kfd_ioctl_export_dmabuf_args ipc_reexport{};
    ipc_reexport.handle = ipc_import.handle;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &ipc_reexport), 0);
    EXPECT_EQ(fcntl(ipc_reexport.dmabuf_fd, F_GETFL) & O_ACCMODE,
              (flags & DRM_RDWR) ? O_RDWR : O_RDONLY);
    void *ipc_read = mmap(nullptr, 4096, PROT_READ, MAP_SHARED, ipc_reexport.dmabuf_fd, 0);
    ASSERT_NE(ipc_read, MAP_FAILED);
    EXPECT_EQ(*static_cast<uint32_t *>(ipc_read), 0xaabbccddu);
    EXPECT_EQ(munmap(ipc_read, 4096), 0);
    EXPECT_EQ(close(ipc_reexport.dmabuf_fd), 0);

    kfd_ioctl_ipc_export_handle_args second_ipc_export{};
    second_ipc_export.handle = ipc_import.handle;
    second_ipc_export.gpu_id = gpu_id;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_IPC_EXPORT_HANDLE, &second_ipc_export), 0);
    kfd_ioctl_ipc_import_handle_args second_ipc_import{};
    std::memcpy(second_ipc_import.share_handle, second_ipc_export.share_handle,
                sizeof(second_ipc_export.share_handle));
    second_ipc_import.gpu_id = gpu_id;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_IPC_IMPORT_HANDLE, &second_ipc_import), 0);
    kfd_ioctl_export_dmabuf_args second_reexport{};
    second_reexport.handle = second_ipc_import.handle;
    ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_EXPORT_DMABUF, &second_reexport), 0);
    EXPECT_EQ(fcntl(second_reexport.dmabuf_fd, F_GETFL) & O_ACCMODE,
              (flags & DRM_RDWR) ? O_RDWR : O_RDONLY);
    EXPECT_EQ(close(second_reexport.dmabuf_fd), 0);
    for (uint64_t handle : {second_ipc_import.handle, ipc_import.handle, kfd_import.handle}) {
      kfd_ioctl_free_memory_of_gpu_args free_args{};
      free_args.handle = handle;
      EXPECT_EQ(ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args), 0);
    }
    va.operation = AMDGPU_VA_OP_UNMAP;
    EXPECT_EQ(ioctl(importer, DRM_AMDGPU_GEM_VA_request(), &va), 0);
    EXPECT_EQ(gem_close(importer, imported), 0);
    EXPECT_EQ(close(importer), 0);
    EXPECT_EQ(close(prime.fd), 0);
    EXPECT_EQ(gem_close(drm, create.out.handle), 0);
  }

  drm_prime_handle missing{};
  missing.handle = 0;
  missing.flags = DRM_CLOEXEC;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_PRIME_HANDLE_TO_FD, &missing), -1);
  EXPECT_EQ(errno, ENOENT);

  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, PrimeReexportPreservesVramOwner) {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  const int exporter = open_drm_render(2);
  ASSERT_GE(exporter, 0);
  const int importer = open_drm_render(1);
  ASSERT_GE(importer, 0);
  uint32_t exporter_id = 0;
  uint32_t importer_id = 0;
  ASSERT_TRUE(read_gpu_id(exporter_id, 2));
  ASSERT_TRUE(read_gpu_id(importer_id, 1));
  ASSERT_NE(exporter_id, importer_id);

  drm_amdgpu_gem_create create{};
  create.in.bo_size = 4096;
  create.in.alignment = 4096;
  create.in.domains = AMDGPU_GEM_DOMAIN_VRAM;
  ASSERT_EQ(ioctl(exporter, DRM_IOCTL_AMDGPU_GEM_CREATE, &create), 0);
  drm_prime_handle prime{};
  prime.handle = create.out.handle;
  prime.flags = DRM_CLOEXEC;
  ASSERT_EQ(ioctl(exporter, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime), 0);
  ASSERT_EQ(gem_close(exporter, create.out.handle), 0);
  ASSERT_EQ(close(exporter), 0);

  drm_prime_handle reexport{};
  ASSERT_TRUE(prime_import(importer, prime.fd, &reexport.handle));
  ASSERT_EQ(close(prime.fd), 0);
  reexport.flags = DRM_CLOEXEC;
  ASSERT_EQ(ioctl(importer, DRM_IOCTL_PRIME_HANDLE_TO_FD, &reexport), 0);
  ASSERT_EQ(gem_close(importer, reexport.handle), 0);
  ASSERT_EQ(close(importer), 0);

  kfd_ioctl_get_dmabuf_info_args info{};
  info.dmabuf_fd = reexport.fd;
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_GET_DMABUF_INFO, &info), 0);
  EXPECT_EQ(info.gpu_id, exporter_id);
  EXPECT_EQ(info.flags, KFD_IOC_ALLOC_MEM_FLAGS_VRAM);
  EXPECT_EQ(close(reexport.fd), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, TimestampUsesAdvertisedDeviceClock) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  uint32_t gpu_id = 0;
  ASSERT_TRUE(read_gpu_id(gpu_id));
  std::ifstream properties("/sys/class/kfd/kfd/topology/nodes/1/properties");
  std::string key;
  uint32_t target = 0;
  while (properties >> key) {
    if (key == "gfx_target_version") {
      properties >> target;
      break;
    }
    std::string ignored;
    properties >> ignored;
  }
  ASSERT_NE(target, 0u);
  const uint32_t clock_khz = target == 90008 || target == 90010                        ? 25'000u
                             : (target >= 90400 && target <= 90402) || target == 90500 ? 100'000u
                                                                                       : 1'000'000u;
  drm_amdgpu_info_device device{};
  ASSERT_TRUE(query_drm_device_info(drm, &device));
  EXPECT_EQ(device.gpu_counter_freq, clock_khz);
  const uint64_t ns_per_tick = 1'000'000u / clock_khz;
  kfd_ioctl_get_clock_counters_args before{}, after{};
  before.gpu_id = after.gpu_id = gpu_id;
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_GET_CLOCK_COUNTERS, &before), 0);
  uint64_t timestamp = 0;
  drm_amdgpu_info query{};
  query.query = AMDGPU_INFO_TIMESTAMP;
  query.return_pointer = reinterpret_cast<uint64_t>(&timestamp);
  query.return_size = sizeof(timestamp);
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_INFO, &query), 0);
  ASSERT_EQ(ioctl(kfd, AMDKFD_IOC_GET_CLOCK_COUNTERS, &after), 0);
  for (const auto &sample : {before, after}) {
    EXPECT_EQ(sample.system_clock_freq, 1'000'000'000u);
    EXPECT_EQ(sample.cpu_clock_counter, sample.system_clock_counter);
    EXPECT_EQ(sample.gpu_clock_counter, sample.system_clock_counter / ns_per_tick);
  }
  EXPECT_LE(before.gpu_clock_counter, timestamp);
  EXPECT_LE(timestamp, after.gpu_clock_counter);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

class InterposerPm4Test : public ::testing::Test {
protected:
  static constexpr uint64_t kAddress = 0x600000000ull;
  int kfd_ = -1;
  int drm_ = -1;
  uint32_t bo_ = 0;
  uint32_t context_ = 0;
  uint32_t input_ = 0;
  uint32_t output_ = 0;
  uint32_t *memory_ = nullptr;
  int private_gem_slot_ = -1;

  void SetUp() override { initialize(); }

  void initialize(bool probe_private_descriptors = true) {
    kfd_ = open_kfd();
    ASSERT_GE(kfd_, 0);
    drm_ = open_drm_render();
    ASSERT_GE(drm_, 0);
    if (probe_private_descriptors) {
      int probe = open("/dev/null", O_RDONLY | O_CLOEXEC);
      ASSERT_GE(probe, 0);
      private_gem_slot_ = fcntl(probe, F_DUPFD_CLOEXEC, 4096);
      // Most PM4 cases do not need a descriptor above the host NOFILE limit.
      // The two replacement cases diagnose an unavailable private slot below.
      if (private_gem_slot_ >= 0) {
        ASSERT_EQ(close(private_gem_slot_), 0);
      }
      ASSERT_EQ(close(probe), 0);
    }
    drm_amdgpu_gem_create create{};
    create.in.bo_size = 8192;
    create.in.alignment = 4096;
    create.in.domains = AMDGPU_GEM_DOMAIN_GTT;
    ASSERT_EQ(ioctl(drm_, DRM_IOCTL_AMDGPU_GEM_CREATE, &create), 0);
    bo_ = create.out.handle;
    drm_amdgpu_gem_mmap mapping{};
    mapping.in.handle = bo_;
    ASSERT_EQ(ioctl(drm_, DRM_IOCTL_AMDGPU_GEM_MMAP, &mapping), 0);
    void *ptr = mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, drm_, mapping.out.addr_ptr);
    ASSERT_NE(ptr, MAP_FAILED);
    memory_ = static_cast<uint32_t *>(ptr);
    drm_amdgpu_gem_va va{};
    va.handle = bo_;
    va.operation = AMDGPU_VA_OP_MAP;
    va.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE | AMDGPU_VM_PAGE_EXECUTABLE;
    va.va_address = kAddress;
    va.map_size = 8192;
    ASSERT_EQ(ioctl(drm_, DRM_AMDGPU_GEM_VA_request(), &va), 0);
    drm_amdgpu_ctx ctx{};
    ctx.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
    ASSERT_EQ(ioctl(drm_, DRM_IOCTL_AMDGPU_CTX, &ctx), 0);
    context_ = ctx.out.alloc.ctx_id;
    for (auto *handle : {&input_, &output_}) {
      drm_syncobj_create sync{};
      ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_CREATE, &sync), 0);
      *handle = sync.handle;
    }
  }

  void TearDown() override {
    if (memory_) {
      munmap(memory_, 8192);
    }
    if (bo_) {
      gem_close(drm_, bo_);
    }
    if (drm_ >= 0) {
      close(drm_);
    }
    if (kfd_ >= 0) {
      close(kfd_);
    }
  }

  int submit(uint32_t dwords, bool wait_input, uint64_t *sequence,
             uint32_t engine = AMDGPU_HW_IP_COMPUTE, uint64_t point = 0, uint32_t fence_handle = 0,
             uint32_t ib_flags = 0) {
    drm_amdgpu_cs_chunk_ib ib{};
    ib.flags = ib_flags;
    ib.va_start = kAddress;
    ib.ib_bytes = dwords * 4;
    ib.ip_type = engine;
    drm_amdgpu_bo_list_entry entry{};
    entry.bo_handle = bo_;
    drm_amdgpu_bo_list_in list{};
    list.bo_number = 1;
    list.bo_info_size = sizeof(entry);
    list.bo_info_ptr = reinterpret_cast<uint64_t>(&entry);
    drm_amdgpu_cs_chunk_syncobj dependency{};
    dependency.handle = input_;
    dependency.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;
    drm_amdgpu_cs_chunk_fence fence{};
    fence.handle = fence_handle ? fence_handle : bo_;
    fence.offset = 4104;
    std::vector<drm_amdgpu_cs_chunk> chunks;
    auto add = [&](uint32_t id, const auto &data) {
      drm_amdgpu_cs_chunk chunk{};
      chunk.chunk_id = id;
      chunk.length_dw = sizeof(data) / 4;
      chunk.chunk_data = reinterpret_cast<uint64_t>(&data);
      chunks.push_back(chunk);
    };
    add(AMDGPU_CHUNK_ID_IB, ib);
    add(AMDGPU_CHUNK_ID_BO_HANDLES, list);
    drm_amdgpu_cs_chunk_syncobj output{};
    output.handle = output_;
    output.point = point;
    if (point) {
      add(AMDGPU_CHUNK_ID_SYNCOBJ_TIMELINE_SIGNAL, output);
    } else {
      add(AMDGPU_CHUNK_ID_SYNCOBJ_OUT, output_);
    }
    add(AMDGPU_CHUNK_ID_FENCE, fence);
    if (wait_input) {
      add(AMDGPU_CHUNK_ID_SYNCOBJ_TIMELINE_WAIT, dependency);
    }
    std::vector<uint64_t> pointers;
    for (auto &chunk : chunks) {
      pointers.push_back(reinterpret_cast<uint64_t>(&chunk));
    }
    drm_amdgpu_cs cs{};
    cs.in.ctx_id = context_;
    cs.in.num_chunks = pointers.size();
    cs.in.chunks = reinterpret_cast<uint64_t>(pointers.data());
    int result = ioctl(drm_, DRM_IOCTL_AMDGPU_CS, &cs);
    *sequence = cs.out.handle;
    return result;
  }

  void check_private_descriptors(bool use_dup3, bool check_sources = false) {
    if (private_gem_slot_ < 0) {
      GTEST_SKIP() << "Private descriptor replacement requires NOFILE above 4096";
    }
    memory_[0] = 0xffff1000;
    memory_[1024] = 0x12345678;
    uint64_t sequence = 0;
    ASSERT_EQ(submit(1, true, &sequence), 0);
    const int replacement = make_sized_memfd(8192);
    ASSERT_GE(replacement, 0);
    const uint64_t marker = 0x1122334455667788ull;
    ASSERT_EQ(pwrite(replacement, &marker, sizeof(marker), 4104), sizeof(marker));
    const int private_sync_slot = fcntl(replacement, F_DUPFD_CLOEXEC, 4096);
    ASSERT_GE(private_sync_slot, 4096);
    ASSERT_EQ(close(private_sync_slot), 0);
    drm_syncobj_handle pending{};
    pending.handle = output_;
    pending.flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE;
    ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &pending), 0);
    ASSERT_EQ(fcntl(private_gem_slot_, F_GETFD), FD_CLOEXEC);
    ASSERT_EQ(fcntl(private_sync_slot, F_GETFD), FD_CLOEXEC);
    if (check_sources) {
      const auto locked = reinterpret_cast<void (*)(void (*)(int))>(
          dlsym(RTLD_DEFAULT, "rj_interposer_test_locked_dup"));
      ASSERT_NE(locked, nullptr);
      {
        const int source = fcntl(replacement, F_DUPFD_CLOEXEC, 4096);
        ASSERT_GE(source, 0);
        locked([](int slot) {
          FILE *stream = fdopen(slot, "r");
          ASSERT_NE(stream, nullptr);
          EXPECT_EQ(fclose(stream), 0);
        });
        EXPECT_EQ(dup2(source, private_gem_slot_), -1);
        EXPECT_EQ(errno, EBADF);
        EXPECT_EQ(fcntl(source, F_GETFD), -1);
        EXPECT_EQ(memory_[1024], 0x12345678u);
      }
      if (getenv("RJ_TEST_FORCE_TOKEN_BACKING")) {
        // Exporting a token requires a private reply pair inside a
        // public fd factory. Neither endpoint may escape as the source.
        const auto hook =
            reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
        ASSERT_NE(hook, nullptr);
        const int source = dup(replacement);
        ASSERT_GE(source, 0);
        auto export_token = [&] {
          FILE *stream = fdopen(source, "r");
          ASSERT_NE(stream, nullptr);
          ASSERT_EQ(fclose(stream), 0);
          drm_prime_handle request{};
          request.handle = bo_;
          request.flags = DRM_RDWR;
          EXPECT_EQ(ioctl(drm_, DRM_IOCTL_PRIME_HANDLE_TO_FD, &request), -1);
          EXPECT_EQ(errno, EBUSY);
          EXPECT_EQ(fcntl(source, F_GETFD), -1);
        };
        hook([](int, void *arg) { (*static_cast<decltype(export_token) *>(arg))(); },
             &export_token);
        EXPECT_EQ(dup2(source, replacement), -1);
        EXPECT_EQ(errno, EBADF);
      }
    }
    // close() must preserve owned backing, while dup2/dup3 relocates it.
    EXPECT_EQ(close(private_gem_slot_), 0);
    EXPECT_EQ(close(private_sync_slot), 0);
    for (int target : {private_gem_slot_, private_sync_slot}) {
      if (check_sources && target == private_gem_slot_) {
        // Keeper tokens are sockets. Relocation should need exactly
        // one spare descriptor for either a token or a native memfd.
        DescriptorLimitGuard guard;
        ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &guard.original), 0);
        rlimit limit = guard.original;
        limit.rlim_cur = static_cast<rlim_t>(target + 1);
        ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limit), 0);
        for (;;) {
          const int extra = static_cast<int>(syscall(SYS_dup, replacement));
          if (extra < 0) {
            break;
          }
          guard.descriptors.push_back(extra);
        }
        ASSERT_EQ(errno, EMFILE);
        ASSERT_FALSE(guard.descriptors.empty());
        ASSERT_EQ(syscall(SYS_close, guard.descriptors.back()), 0);
        guard.descriptors.pop_back();
        EXPECT_EQ(dup2(replacement, target), target);
        continue;
      }
      ASSERT_EQ(use_dup3 ? dup3(replacement, target, O_CLOEXEC) : dup2(replacement, target),
                target);
    }
    drm_amdgpu_gem_mmap mapping{};
    mapping.in.handle = bo_;
    ASSERT_EQ(ioctl(drm_, DRM_IOCTL_AMDGPU_GEM_MMAP, &mapping), 0);
    auto *alias = static_cast<uint32_t *>(
        mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, drm_, mapping.out.addr_ptr));
    ASSERT_NE(alias, MAP_FAILED);
    EXPECT_EQ(alias[1024], 0x12345678u);
    EXPECT_EQ(munmap(alias, 8192), 0);
    drm_syncobj_array signal{};
    signal.handles = reinterpret_cast<uint64_t>(&input_);
    signal.count_handles = 1;
    ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_SIGNAL, &signal), 0);
    ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(2))), 0);
    pollfd poll_fd{pending.fd, POLLIN, 0};
    ASSERT_EQ(poll(&poll_fd, 1, 2000), 1);
    uint64_t notified = 0;
    ASSERT_EQ(read(pending.fd, &notified, sizeof(notified)), sizeof(notified));
    EXPECT_EQ(notified, 1u);
    uint64_t fence = 0;
    std::memcpy(&fence, memory_ + 1026, sizeof(fence));
    EXPECT_EQ(fence, sequence);
    ASSERT_EQ(close(pending.fd), 0);
    ASSERT_EQ(gem_close(drm_, bo_), 0);
    bo_ = 0;
    for (int target : {private_gem_slot_, private_sync_slot}) {
      uint64_t value = 0;
      ASSERT_EQ(pread(target, &value, sizeof(value), 4104), sizeof(value));
      EXPECT_EQ(value, marker);
      EXPECT_EQ(close(target), 0);
    }
    EXPECT_EQ(close(replacement), 0);
  }

  int submit_load_shader(bool vector, bool mapped) {
    const uint64_t code = kAddress + 4608;
    const uint64_t data = kAddress + (mapped ? 6144 : 0x100000);
    const uint32_t packet[] = {0xc0037600,
                               0x207,
                               1,
                               1,
                               1,
                               0xc0027600,
                               0x20c,
                               uint32_t(code >> 8),
                               uint32_t(code >> 40),
                               0xc0017600,
                               0x213,
                               2u << 1,
                               0xc0027600,
                               0x240,
                               uint32_t(data),
                               uint32_t(data >> 32),
                               0xc0031500,
                               1,
                               1,
                               1,
                               0x8001};
    std::memcpy(memory_, packet, sizeof(packet));
    // s_load_b32 s2, s[0:1], 0; s_waitcnt lgkmcnt(0); s_endpgm.
    const uint32_t scalar[] = {0xf4000080, 0xf8000000, 0xbf89fc07, 0xbfb00000};
    // v_mov_b32 v0, 0; global_load_b32 v1, v0, s[0:1]; wait; s_endpgm.
    const uint32_t rdna3[] = {0x7e000280, 0xdc520000, 0x01000000, 0xbf8903f7, 0xbfb00000};
    const uint32_t rdna4[] = {0x7e000280, 0xee050000, 0x00000001, 0, 0xbfc00000, 0xbfb00000};
    const uint32_t *shader = scalar;
    size_t bytes = sizeof(scalar);
    if (vector) {
      drm_amdgpu_info_device device{};
      drm_amdgpu_info info{};
      info.query = AMDGPU_INFO_DEV_INFO;
      info.return_pointer = reinterpret_cast<uint64_t>(&device);
      info.return_size = sizeof(device);
      if (ioctl(drm_, DRM_IOCTL_AMDGPU_INFO, &info) != 0) {
        return -1;
      }
      const bool is_rdna4 = device.family == AMDGPU_FAMILY_GC_12_0_0;
      shader = is_rdna4 ? rdna4 : rdna3;
      bytes = is_rdna4 ? sizeof(rdna4) : sizeof(rdna3);
    }
    std::memcpy(memory_ + 1152, shader, bytes);
    uint64_t sequence = 0;
    return submit(std::size(packet), false, &sequence);
  }

  int wait_output(int64_t deadline) {
    drm_syncobj_wait wait{};
    wait.handles = reinterpret_cast<uint64_t>(&output_);
    wait.count_handles = 1;
    wait.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
    wait.timeout_nsec = deadline;
    return ioctl(drm_, DRM_IOCTL_SYNCOBJ_WAIT, &wait);
  }

  int query_submission(uint64_t sequence, uint64_t timeout, uint64_t *busy,
                       uint32_t engine = AMDGPU_HW_IP_COMPUTE, uint32_t ring = 0) {
    drm_amdgpu_wait_cs wait{};
    wait.in.handle = sequence;
    wait.in.timeout = timeout;
    wait.in.ip_type = engine;
    wait.in.ring = ring;
    wait.in.ctx_id = context_;
    const int rc = ioctl(drm_, DRM_IOCTL_AMDGPU_WAIT_CS, &wait);
    *busy = wait.out.status;
    return rc;
  }

  void write_gpu_word(uint64_t address, uint32_t value) {
    const uint32_t packet[] = {0xc0033700, 5u << 8, uint32_t(address), uint32_t(address >> 32),
                               value};
    std::memcpy(memory_, packet, sizeof(packet));
    uint64_t sequence = 0;
    ASSERT_EQ(submit(std::size(packet), false, &sequence), 0);
    uint64_t busy = 1;
    ASSERT_EQ(query_submission(sequence, monotonic_deadline_after(std::chrono::seconds(5)), &busy),
              0);
    EXPECT_EQ(busy, 0u);
  }
};

TEST_F(InterposerPm4Test, UnsupportedGdsResetLeavesQueueUsable) {
  memory_[0] = 0xffff1000; // PM4 NOP.
  uint64_t sequence = 0;
  EXPECT_EQ(
      submit(1, false, &sequence, AMDGPU_HW_IP_COMPUTE, 0, 0, AMDGPU_IB_FLAG_RESET_GDS_MAX_WAVE_ID),
      -1);
  EXPECT_EQ(errno, EINVAL);

  ASSERT_EQ(submit(1, false, &sequence), 0);
  EXPECT_EQ(sequence, 1u);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(2))), 0);
}

TEST_F(InterposerPm4Test, KfdResidentVaRejectsGemMapAndReplace) {
  constexpr size_t kBytes = 4096;
  uint32_t gpu_id = 0;
  std::ifstream gpu_id_file("/sys/class/kfd/kfd/topology/nodes/1/gpu_id");
  ASSERT_TRUE(gpu_id_file >> gpu_id);
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = gpu_id;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(ioctl(kfd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  const uint64_t address = allocation.va_addr;
  auto *host = static_cast<uint32_t *>(mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                                            kfd_, static_cast<off_t>(allocation.mmap_offset)));
  ASSERT_NE(host, MAP_FAILED);
  kfd_ioctl_map_memory_to_gpu_args grant{};
  grant.handle = allocation.handle;
  grant.n_devices = 1;
  grant.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(ioctl(kfd_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &grant), 0);
  write_gpu_word(address, 0x11223344);
  ASSERT_EQ(host[0], 0x11223344u);

  const int dmabuf = make_sized_memfd(kBytes);
  ASSERT_GE(dmabuf, 0);
  uint32_t gem_handle = 0;
  ASSERT_TRUE(prime_import(drm_, dmabuf, &gem_handle));
  drm_syncobj_create timeline{};
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_CREATE, &timeline), 0);
  drm_amdgpu_gem_va update{};
  update.handle = gem_handle;
  update.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  update.va_address = address;
  update.map_size = kBytes;
  update.vm_timeline_syncobj_out = timeline.handle;
  for (uint32_t operation : {AMDGPU_VA_OP_MAP, AMDGPU_VA_OP_REPLACE}) {
    update.operation = operation;
    ++update.vm_timeline_point;
    errno = 0;
    const int update_rc = ioctl(drm_, DRM_AMDGPU_GEM_VA_request(), &update);
    EXPECT_EQ(update_rc, -1);
    EXPECT_EQ(errno, EINVAL);

    uint32_t handle = timeline.handle;
    uint64_t point = update.vm_timeline_point;
    drm_syncobj_timeline_wait wait{};
    wait.handles = reinterpret_cast<uint64_t>(&handle);
    wait.points = reinterpret_cast<uint64_t>(&point);
    wait.count_handles = 1;
    wait.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;
    wait.timeout_nsec = monotonic_deadline_after(std::chrono::milliseconds(10));
    EXPECT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), -1);
    EXPECT_EQ(errno, ETIME);

    if (update_rc == -1) {
      const uint32_t value = 0x12340000u + operation;
      write_gpu_word(address, value);
      EXPECT_EQ(host[0], value) << "rejected GEM update changed the KFD translation";
    }
  }

  update.operation = AMDGPU_VA_OP_UNMAP;
  update.vm_timeline_syncobj_out = 0;
  errno = 0;
  EXPECT_EQ(ioctl(drm_, DRM_AMDGPU_GEM_VA_request(), &update), -1);
  EXPECT_EQ(errno, EINVAL) << "rejected GEM update left a range record";
  drm_syncobj_destroy destroy{};
  destroy.handle = timeline.handle;
  EXPECT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);
  EXPECT_EQ(gem_close(drm_, gem_handle), 0);
  EXPECT_EQ(close(dmabuf), 0);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(ioctl(kfd_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(munmap(host, kBytes), 0);
}

TEST_F(InterposerPm4Test, GemResidentVaRejectsCallerVaKfdAllocation) {
  constexpr size_t kBytes = 4096;
  auto *host = static_cast<uint32_t *>(
      mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(host, MAP_FAILED);
  const uint64_t address = reinterpret_cast<uint64_t>(host);
  const int dmabuf = make_sized_memfd(kBytes);
  ASSERT_GE(dmabuf, 0);
  auto *gem_host =
      static_cast<uint32_t *>(mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED, dmabuf, 0));
  ASSERT_NE(gem_host, MAP_FAILED);
  uint32_t gem_handle = 0;
  ASSERT_TRUE(prime_import(drm_, dmabuf, &gem_handle));
  drm_amdgpu_gem_va map{};
  map.handle = gem_handle;
  map.operation = AMDGPU_VA_OP_MAP;
  map.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  map.va_address = address;
  map.map_size = kBytes;
  ASSERT_EQ(ioctl(drm_, DRM_AMDGPU_GEM_VA_request(), &map), 0);
  write_gpu_word(address, 0x12345678);
  ASSERT_EQ(gem_host[0], 0x12345678u);

  uint32_t gpu_id = 0;
  std::ifstream gpu_id_file("/sys/class/kfd/kfd/topology/nodes/1/gpu_id");
  ASSERT_TRUE(gpu_id_file >> gpu_id);
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = address;
  allocation.mmap_offset = address;
  allocation.size = kBytes;
  allocation.gpu_id = gpu_id;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  errno = 0;
  const int allocation_rc = ioctl(kfd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation);
  EXPECT_EQ(allocation_rc, -1);
  EXPECT_EQ(errno, EINVAL);
  if (allocation_rc == -1) {
    write_gpu_word(address, 0x87654321);
    EXPECT_EQ(gem_host[0], 0x87654321u) << "rejected KFD allocation changed the GEM translation";
    EXPECT_EQ(host[0], 0u);
  }

  if (allocation_rc == 0) {
    kfd_ioctl_free_memory_of_gpu_args free{};
    free.handle = allocation.handle;
    EXPECT_EQ(ioctl(kfd_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  }
  map.operation = AMDGPU_VA_OP_UNMAP;
  EXPECT_EQ(ioctl(drm_, DRM_AMDGPU_GEM_VA_request(), &map), 0);
  EXPECT_EQ(gem_close(drm_, gem_handle), 0);
  EXPECT_EQ(munmap(gem_host, kBytes), 0);
  EXPECT_EQ(close(dmabuf), 0);
  EXPECT_EQ(munmap(host, kBytes), 0);
}

TEST_F(InterposerPm4Test, GemResidentVaRejectsCallerVaKfdDmabufImport) {
  constexpr size_t kBytes = 4096;
  auto *host = static_cast<uint32_t *>(
      mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(host, MAP_FAILED);
  const uint64_t address = reinterpret_cast<uint64_t>(host);
  const int gem_dmabuf = make_sized_memfd(kBytes);
  ASSERT_GE(gem_dmabuf, 0);
  auto *gem_host = static_cast<uint32_t *>(
      mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED, gem_dmabuf, 0));
  ASSERT_NE(gem_host, MAP_FAILED);
  uint32_t gem_handle = 0;
  ASSERT_TRUE(prime_import(drm_, gem_dmabuf, &gem_handle));
  drm_amdgpu_gem_va map{};
  map.handle = gem_handle;
  map.operation = AMDGPU_VA_OP_MAP;
  map.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  map.va_address = address;
  map.map_size = kBytes;
  ASSERT_EQ(ioctl(drm_, DRM_AMDGPU_GEM_VA_request(), &map), 0);
  write_gpu_word(address, 0x12345678);
  ASSERT_EQ(gem_host[0], 0x12345678u);

  uint32_t gpu_id = 0;
  std::ifstream gpu_id_file("/sys/class/kfd/kfd/topology/nodes/1/gpu_id");
  ASSERT_TRUE(gpu_id_file >> gpu_id);
  kfd_ioctl_alloc_memory_of_gpu_args probe{};
  probe.size = kBytes;
  probe.gpu_id = gpu_id;
  probe.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(ioctl(kfd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &probe), 0);
  kfd_ioctl_free_memory_of_gpu_args probe_free{};
  probe_free.handle = probe.handle;
  ASSERT_EQ(ioctl(kfd_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &probe_free), 0);
  const uint64_t next_kfd_handle = probe.handle + 1;
  const int import_dmabuf = make_sized_memfd(kBytes);
  ASSERT_GE(import_dmabuf, 0);
  const auto open_fd_count = [] {
    DIR *directory = opendir("/proc/self/fd");
    if (!directory) {
      return size_t{0};
    }
    size_t count = 0;
    while (dirent *entry = readdir(directory)) {
      if (entry->d_name[0] != '.') {
        ++count;
      }
    }
    closedir(directory);
    return count;
  };
  const size_t fds_before = open_fd_count();
  ASSERT_GT(fds_before, 0u);
  constexpr uint64_t kUnpublishedHandle = 0xdecafbad12345678ull;
  kfd_ioctl_import_dmabuf_args imported{};
  imported.va_addr = address;
  imported.handle = kUnpublishedHandle;
  imported.gpu_id = gpu_id;
  imported.dmabuf_fd = import_dmabuf;
  errno = 0;
  const int import_rc = ioctl(kfd_, AMDKFD_IOC_IMPORT_DMABUF, &imported);
  const int import_errno = errno;
  EXPECT_EQ(import_rc, -1);
  EXPECT_EQ(import_errno, EINVAL);
  EXPECT_EQ(imported.handle, kUnpublishedHandle);
  EXPECT_EQ(open_fd_count(), fds_before) << "rejected import retained a duplicated dmabuf fd";

  kfd_ioctl_map_memory_to_gpu_args unexpected_grant{};
  unexpected_grant.handle = next_kfd_handle;
  unexpected_grant.n_devices = 1;
  unexpected_grant.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  errno = 0;
  const int grant_rc = ioctl(kfd_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &unexpected_grant);
  EXPECT_EQ(grant_rc, -1);
  EXPECT_EQ(errno, EINVAL) << "rejected import retained a KFD allocation record";
  kfd_ioctl_free_memory_of_gpu_args free{};
  if (import_rc == -1) {
    if (grant_rc == -1) {
      write_gpu_word(address, 0x87654321);
      EXPECT_EQ(gem_host[0], 0x87654321u) << "rejected import changed the GEM translation";
      EXPECT_EQ(host[0], 0u);
    } else {
      free.handle = next_kfd_handle;
      EXPECT_EQ(ioctl(kfd_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
    }
  } else {
    free.handle = imported.handle;
    EXPECT_EQ(ioctl(kfd_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  }

  map.operation = AMDGPU_VA_OP_UNMAP;
  EXPECT_EQ(ioctl(drm_, DRM_AMDGPU_GEM_VA_request(), &map), 0);
  EXPECT_EQ(gem_close(drm_, gem_handle), 0);
  EXPECT_EQ(close(import_dmabuf), 0);
  EXPECT_EQ(munmap(gem_host, kBytes), 0);
  EXPECT_EQ(close(gem_dmabuf), 0);
  EXPECT_EQ(munmap(host, kBytes), 0);
}

TEST_F(InterposerPm4Test, KfdGrantWithoutPteRejectsGemMap) {
  constexpr size_t kBytes = 4096;
  uint32_t gpu_id = 0;
  std::ifstream gpu_id_file("/sys/class/kfd/kfd/topology/nodes/1/gpu_id");
  ASSERT_TRUE(gpu_id_file >> gpu_id);
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = gpu_id;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(ioctl(kfd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_map_memory_to_gpu_args grant{};
  grant.handle = allocation.handle;
  grant.n_devices = 1;
  grant.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(ioctl(kfd_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &grant), 0);

  const int dmabuf = make_sized_memfd(kBytes);
  ASSERT_GE(dmabuf, 0);
  uint32_t gem_handle = 0;
  ASSERT_TRUE(prime_import(drm_, dmabuf, &gem_handle));
  drm_amdgpu_gem_va map{};
  map.handle = gem_handle;
  map.operation = AMDGPU_VA_OP_MAP;
  map.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  map.va_address = allocation.va_addr;
  map.map_size = kBytes;
  errno = 0;
  EXPECT_EQ(ioctl(drm_, DRM_AMDGPU_GEM_VA_request(), &map), -1);
  EXPECT_EQ(errno, EINVAL);
  map.operation = AMDGPU_VA_OP_UNMAP;
  errno = 0;
  EXPECT_EQ(ioctl(drm_, DRM_AMDGPU_GEM_VA_request(), &map), -1);
  EXPECT_EQ(errno, EINVAL) << "rejected GEM map left a range record";

  auto *host = static_cast<uint32_t *>(mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                                            kfd_, static_cast<off_t>(allocation.mmap_offset)));
  ASSERT_NE(host, MAP_FAILED);
  write_gpu_word(allocation.va_addr, 0x12345678);
  EXPECT_EQ(host[0], 0x12345678u);

  EXPECT_EQ(gem_close(drm_, gem_handle), 0);
  EXPECT_EQ(close(dmabuf), 0);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(ioctl(kfd_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(munmap(host, kBytes), 0);
}

TEST_F(InterposerPm4Test, SameBoPrimeMapRejectsActiveKfdVaAndAllowsDisjointVa) {
  constexpr size_t kBytes = 4096;
  constexpr uint64_t kAliasOffset = 0x1000000;
  uint32_t gpu_id = 0;
  std::ifstream gpu_id_file("/sys/class/kfd/kfd/topology/nodes/1/gpu_id");
  ASSERT_TRUE(gpu_id_file >> gpu_id);
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = gpu_id;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(ioctl(kfd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  auto *host = static_cast<uint32_t *>(mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                                            kfd_, static_cast<off_t>(allocation.mmap_offset)));
  ASSERT_NE(host, MAP_FAILED);
  kfd_ioctl_map_memory_to_gpu_args grant{};
  grant.handle = allocation.handle;
  grant.n_devices = 1;
  grant.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(ioctl(kfd_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &grant), 0);
  kfd_ioctl_export_dmabuf_args exported{};
  exported.handle = allocation.handle;
  ASSERT_EQ(ioctl(kfd_, AMDKFD_IOC_EXPORT_DMABUF, &exported), 0);
  uint32_t gem_handle = 0;
  ASSERT_TRUE(prime_import(drm_, exported.dmabuf_fd, &gem_handle));
  drm_amdgpu_gem_va map{};
  map.handle = gem_handle;
  map.operation = AMDGPU_VA_OP_MAP;
  map.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  map.va_address = allocation.va_addr;
  map.map_size = kBytes;
  errno = 0;
  const int overlap_rc = ioctl(drm_, DRM_AMDGPU_GEM_VA_request(), &map);
  EXPECT_EQ(overlap_rc, -1);
  EXPECT_EQ(errno, EINVAL);
  map.operation = AMDGPU_VA_OP_UNMAP;
  errno = 0;
  EXPECT_EQ(ioctl(drm_, DRM_AMDGPU_GEM_VA_request(), &map), -1);
  EXPECT_EQ(errno, EINVAL) << "rejected same-BO map left a GEM range record";

  map.operation = AMDGPU_VA_OP_MAP;
  map.va_address = allocation.va_addr + kAliasOffset;
  ASSERT_EQ(ioctl(drm_, DRM_AMDGPU_GEM_VA_request(), &map), 0);

  write_gpu_word(map.va_address, 0x12345678);
  EXPECT_EQ(host[0], 0x12345678u);
  if (overlap_rc == -1) {
    write_gpu_word(allocation.va_addr, 0x87654321);
    EXPECT_EQ(host[0], 0x87654321u);
  }

  map.operation = AMDGPU_VA_OP_UNMAP;
  EXPECT_EQ(ioctl(drm_, DRM_AMDGPU_GEM_VA_request(), &map), 0);
  EXPECT_EQ(gem_close(drm_, gem_handle), 0);
  EXPECT_EQ(close(exported.dmabuf_fd), 0);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(ioctl(kfd_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(munmap(host, kBytes), 0);
}

TEST_F(InterposerPm4Test, SubmissionFenceQueryPollsAndWaitsForCompletion) {
  uint64_t busy = 99;
  ASSERT_EQ(query_submission(0, 0, &busy), 0);
  EXPECT_EQ(busy, 0u);
  ASSERT_EQ(query_submission(UINT64_MAX, 0, &busy), 0);
  EXPECT_EQ(busy, 0u);
  memory_[0] = 0xffff1000;
  uint64_t sequence = 0;
  ASSERT_EQ(submit(1, true, &sequence), 0);
  EXPECT_EQ(sequence, 1u);
  ASSERT_EQ(query_submission(sequence, 0, &busy), 0);
  EXPECT_EQ(busy, 1u);
  ASSERT_EQ(
      query_submission(UINT64_MAX, monotonic_deadline_after(std::chrono::milliseconds(10)), &busy),
      0);
  EXPECT_EQ(busy, 1u);
  int signal_rc = -1;
  std::thread release([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    drm_syncobj_array signal{};
    signal.handles = reinterpret_cast<uint64_t>(&input_);
    signal.count_handles = 1;
    signal_rc = ioctl(drm_, DRM_IOCTL_SYNCOBJ_SIGNAL, &signal);
  });
  const int rc =
      query_submission(sequence, monotonic_deadline_after(std::chrono::seconds(5)), &busy);
  release.join();
  EXPECT_EQ(signal_rc, 0);
  EXPECT_EQ(rc, 0);
  EXPECT_EQ(busy, 0u);
  EXPECT_EQ(query_submission(sequence, UINT64_MAX, &busy), 0);
  EXPECT_EQ(busy, 0u);
}

TEST_F(InterposerPm4Test, SubmissionFenceSequencesAreLocalToContextAndEngine) {
  memory_[0] = 0xffff1000;
  uint64_t pending = 0, graphics = 0, other = 0, busy = 99;
  ASSERT_EQ(submit(1, true, &pending), 0);
  ASSERT_EQ(submit(1, false, &graphics, AMDGPU_HW_IP_GFX), 0);
  EXPECT_EQ(pending, 1u);
  EXPECT_EQ(graphics, 1u);
  ASSERT_EQ(query_submission(graphics, monotonic_deadline_after(std::chrono::seconds(5)), &busy,
                             AMDGPU_HW_IP_GFX),
            0);
  EXPECT_EQ(busy, 0u);
  ASSERT_EQ(query_submission(pending, 0, &busy), 0);
  EXPECT_EQ(busy, 1u);
  const uint32_t original = context_;
  drm_amdgpu_ctx ctx{};
  ctx.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_AMDGPU_CTX, &ctx), 0);
  context_ = ctx.out.alloc.ctx_id;
  ASSERT_EQ(submit(1, false, &other), 0);
  EXPECT_EQ(other, 1u);
  ASSERT_EQ(query_submission(other, monotonic_deadline_after(std::chrono::seconds(5)), &busy), 0);
  EXPECT_EQ(busy, 0u);
  context_ = original;
  ASSERT_EQ(query_submission(pending, 0, &busy), 0);
  EXPECT_EQ(busy, 1u);
  drm_syncobj_array signal{};
  signal.handles = reinterpret_cast<uint64_t>(&input_);
  signal.count_handles = 1;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_SIGNAL, &signal), 0);
  EXPECT_EQ(query_submission(pending, monotonic_deadline_after(std::chrono::seconds(5)), &busy), 0);
}

TEST_F(InterposerPm4Test, SubmissionFenceQueryRejectsInvalidIdentityAndReportsFailure) {
  uint64_t busy = 99;
  EXPECT_EQ(query_submission(1, 0, &busy), -1);
  EXPECT_EQ(errno, EINVAL);
  EXPECT_EQ(query_submission(0, 0, &busy, AMDGPU_HW_IP_DMA), -1);
  EXPECT_EQ(errno, EINVAL);
  EXPECT_EQ(query_submission(0, 0, &busy, AMDGPU_HW_IP_COMPUTE, 4), -1);
  EXPECT_EQ(errno, EINVAL);
  const uint32_t original = context_;
  context_ = UINT32_MAX;
  EXPECT_EQ(query_submission(0, 0, &busy), -1);
  EXPECT_EQ(errno, EINVAL);
  context_ = original;
  memory_[0] = 0xc000ff00;
  memory_[1] = 0;
  uint64_t sequence = 0;
  ASSERT_EQ(submit(2, false, &sequence), 0);
  EXPECT_EQ(query_submission(sequence, monotonic_deadline_after(std::chrono::seconds(5)), &busy),
            -1);
  EXPECT_EQ(errno, EIO);
  EXPECT_EQ(query_submission(UINT64_MAX, 0, &busy), -1);
  EXPECT_EQ(errno, EIO);
}

TEST_F(InterposerPm4Test, SubmissionFenceQueryRetiresOldHistory) {
  memory_[0] = 0xffff1000;
  uint64_t sequence = 0, busy = 99;
  for (uint64_t i = 1; i <= 80; ++i) {
    ASSERT_EQ(submit(1, false, &sequence), 0);
    EXPECT_EQ(sequence, i);
    ASSERT_EQ(query_submission(sequence, monotonic_deadline_after(std::chrono::seconds(5)), &busy),
              0);
    EXPECT_EQ(busy, 0u);
  }
  EXPECT_EQ(query_submission(1, 0, &busy), 0);
  EXPECT_EQ(busy, 0u);
  EXPECT_EQ(query_submission(sequence + 1, 0, &busy), -1);
  EXPECT_EQ(errno, EINVAL);
}

TEST_F(InterposerPm4Test, TransferWaitsForSubmissionWithoutWaitingForCompletion) {
  drm_syncobj_create target{};
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_CREATE, &target), 0);
  drm_syncobj_transfer transfer{};
  transfer.src_handle = output_;
  transfer.dst_handle = target.handle;
  EXPECT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_TRANSFER, &transfer), -1);
  EXPECT_EQ(errno, EINVAL);
  transfer.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
  EXPECT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_TRANSFER, &transfer), -1);
  EXPECT_EQ(errno, EINVAL);
  transfer.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;
  std::atomic<bool> started{false};
  int transfer_rc = -1;
  std::thread worker([&] {
    started.store(true, std::memory_order_release);
    transfer_rc = ioctl(drm_, DRM_IOCTL_SYNCOBJ_TRANSFER, &transfer);
  });
  while (!started.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  memory_[0] = 0xffff1000;
  uint64_t sequence = 0;
  const int submit_rc = submit(1, true, &sequence);
  worker.join();
  ASSERT_EQ(submit_rc, 0);
  ASSERT_EQ(transfer_rc, 0);
  drm_syncobj_wait wait{};
  wait.handles = reinterpret_cast<uint64_t>(&target.handle);
  wait.count_handles = 1;
  EXPECT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_WAIT, &wait), -1);
  EXPECT_EQ(errno, ETIME);
  drm_syncobj_array signal{};
  signal.handles = reinterpret_cast<uint64_t>(&input_);
  signal.count_handles = 1;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_SIGNAL, &signal), 0);
  wait.timeout_nsec = monotonic_deadline_after(std::chrono::seconds(5));
  EXPECT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_WAIT, &wait), 0);
  drm_syncobj_destroy destroy{};
  destroy.handle = target.handle;
  EXPECT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);
}

TEST_F(InterposerPm4Test, GraphicsRegistersRetainAllPacketForms) {
  std::vector<uint32_t> packets;
  const auto emit = [&](uint32_t opcode, std::initializer_list<uint32_t> words) {
    packets.push_back(0xc0000000 | ((words.size() - 1) << 16) | (opcode << 8));
    packets.insert(packets.end(), words.begin(), words.end());
  };
  emit(0x69, {0x300, 0x11111111, 0x22222222});
  emit(0xb8, {0x302, 0x33333333, 0x303, 0x44444444});
  emit(0xb9, {4, 0x03050304, 0x55555555, 0x66666666, 0x03070306, 0x77777777, 0x88888888});
  emit(0x79, {0x440, 0x99999999});
  emit(0x7a, {0x10000242, 4});
  emit(0xbe, {0x441, 0xaaaaaaaa, 0x442, 0xbbbbbbbb});
  emit(0x9b, {0x30000087, 0xcccccccc});
  const std::array<uint32_t, 13> registers{0xa300, 0xa301, 0xa302, 0xa303, 0xa304, 0xa305, 0xa306,
                                           0xa307, 0xc440, 0xc242, 0xc441, 0xc442, 0x2c87};
  for (uint32_t i = 0; i < registers.size(); ++i) {
    emit(0x40,
         {5u << 8, registers[i], 0, uint32_t(kAddress + 6144 + i * 4), uint32_t(kAddress >> 32)});
  }
  std::memcpy(memory_, packets.data(), packets.size() * 4);
  uint64_t sequence = 0;
  ASSERT_EQ(submit(packets.size(), false, &sequence, AMDGPU_HW_IP_GFX), 0);
  ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), 0);
  const std::array<uint32_t, 13> expected{
      0x11111111, 0x22222222, 0x33333333, 0x44444444, 0x55555555, 0x66666666, 0x77777777,
      0x88888888, 0x99999999, 4,          0xaaaaaaaa, 0xbbbbbbbb, 0xcccccccc};
  for (uint32_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(memory_[1536 + i], expected[i]) << "register " << std::hex << registers[i];
  }
}

TEST_F(InterposerPm4Test, ContextMaskedUpdatesAndTranslationPrefetchPreserveOtherState) {
  const uint32_t packet[] = {0xc0026900,
                             0x300,
                             0xa5a5a5a5,
                             0x12345678,
                             0xc0025100,
                             0x300,
                             0x00ff00ff,
                             0xffff0000,
                             0xc0025100,
                             0x301,
                             0,
                             0xffffffff,
                             0xc0035d00,
                             0x4000000f,
                             uint32_t(kAddress + 4096),
                             uint32_t(kAddress >> 32),
                             1,
                             0xc0044000,
                             (5u << 8) | (1u << 16),
                             0xa300,
                             0,
                             uint32_t(kAddress + 6144),
                             uint32_t(kAddress >> 32)};
  memory_[1024] = 0xabcdef12;
  std::memcpy(memory_, packet, sizeof(packet));
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), false, &sequence, AMDGPU_HW_IP_GFX), 0);
  ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), 0);
  EXPECT_EQ(memory_[1536], 0xa5ffa500);
  EXPECT_EQ(memory_[1537], 0x12345678);
  EXPECT_EQ(memory_[1024], 0xabcdef12);
}

TEST_F(InterposerPm4Test, DispatchInterleaveShadowIsQualifiedForGfx12) {
  drm_amdgpu_info_device device{};
  drm_amdgpu_info info{};
  info.query = AMDGPU_INFO_DEV_INFO;
  info.return_pointer = reinterpret_cast<uint64_t>(&device);
  info.return_size = sizeof(device);
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_AMDGPU_INFO, &info), 0);
  const uint32_t packet[] = {0xc0019b00,
                             0x2000022f,
                             0x40,
                             0xc0044000,
                             5u << 8,
                             0x2e2f,
                             0,
                             uint32_t(kAddress + 6144),
                             uint32_t(kAddress >> 32)};
  std::memcpy(memory_, packet, sizeof(packet));
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), false, &sequence, AMDGPU_HW_IP_GFX), 0);
  const int rc = wait_output(monotonic_deadline_after(std::chrono::seconds(5)));
  if (device.family == AMDGPU_FAMILY_GC_12_0_0) {
    EXPECT_EQ(rc, 0);
    EXPECT_EQ(memory_[1536], 0x40);
  } else {
    EXPECT_EQ(rc, -1);
    EXPECT_EQ(errno, EIO);
  }
}

TEST_F(InterposerPm4Test, ComputeTranslationPrefetchIgnoresPfpSelector) {
  const uint32_t packet[] = {
      0xc0035d00, 0x40000004, uint32_t(kAddress),        uint32_t(kAddress >> 32), 1,
      0xc0033700, 5u << 8,    uint32_t(kAddress + 6144), uint32_t(kAddress >> 32), 0x12345678};
  std::memcpy(memory_, packet, sizeof(packet));
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), false, &sequence), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(2))), 0);
  EXPECT_EQ(memory_[1536], 0x12345678u);
}

TEST_F(InterposerPm4Test, StreamoutQuerySamplesAllFourMemoryCounterPairs) {
  drm_amdgpu_info_device device{};
  ASSERT_TRUE(query_drm_device_info(drm_, &device));
  const uint64_t source = kAddress + 5120, destination = kAddress + 6144;
  std::vector<uint32_t> packets;
  for (uint32_t stream = 0; stream < 4; ++stream) {
    // Distinct 64-bit counters, including a counter with its high bit already set.
    memory_[1284 + 4 * stream] = 17 + stream;
    memory_[1285 + 4 * stream] = 3 + stream;
    memory_[1286 + 4 * stream] = 31 + stream;
    memory_[1287 + 4 * stream] = 0x80000005 + stream;
    const uint64_t target = destination + 16 * stream;
    packets.insert(packets.end(), {0xc004c300, uint32_t(source), uint32_t(source >> 32), stream,
                                   uint32_t(target), uint32_t(target >> 32)});
  }
  std::fill_n(memory_ + 1536, 18, 0xdeadbeef);
  std::memcpy(memory_, packets.data(), packets.size() * 4);
  uint64_t sequence = 0;
  ASSERT_EQ(submit(packets.size(), false, &sequence, AMDGPU_HW_IP_GFX), 0);
  const int rc = wait_output(monotonic_deadline_after(std::chrono::seconds(5)));
  if (device.family != AMDGPU_FAMILY_GC_12_0_0) {
    EXPECT_EQ(rc, -1);
    EXPECT_EQ(errno, EIO);
    EXPECT_EQ(memory_[1536], 0xdeadbeef);
    return;
  }
  ASSERT_EQ(rc, 0);
  for (uint32_t stream = 0; stream < 4; ++stream) {
    EXPECT_EQ(memory_[1536 + 4 * stream], 17 + stream);
    EXPECT_EQ(memory_[1537 + 4 * stream], 0x80000003 + stream);
    EXPECT_EQ(memory_[1538 + 4 * stream], 31 + stream);
    EXPECT_EQ(memory_[1539 + 4 * stream], 0x80000005 + stream);
    EXPECT_EQ(memory_[1285 + 4 * stream], 3 + stream);
  }
  EXPECT_EQ(memory_[1552], 0xdeadbeef);
}

TEST_F(InterposerPm4Test, StreamoutQueryEventMarksZeroCounterSamplesValid) {
  drm_amdgpu_info_device device{};
  ASSERT_TRUE(query_drm_device_info(drm_, &device));
  std::vector<uint32_t> packets;
  for (uint32_t stream = 0; stream < 4; ++stream) {
    const uint64_t target = kAddress + 6144 + 16 * stream;
    packets.insert(packets.end(), {0xc0024600, 15 | ((stream + 8) << 8), uint32_t(target),
                                   uint32_t(target >> 32)});
  }
  std::fill_n(memory_ + 1536, 18, 0xdeadbeef);
  std::memcpy(memory_, packets.data(), packets.size() * 4);
  uint64_t sequence = 0;
  ASSERT_EQ(submit(packets.size(), false, &sequence, AMDGPU_HW_IP_GFX), 0);
  const int rc = wait_output(monotonic_deadline_after(std::chrono::seconds(5)));
  if (device.family != AMDGPU_FAMILY_GC_11_0_0 && device.family != AMDGPU_FAMILY_GC_11_5_0) {
    EXPECT_EQ(rc, -1);
    EXPECT_EQ(errno, EIO);
    EXPECT_EQ(memory_[1536], 0xdeadbeef);
    return;
  }
  ASSERT_EQ(rc, 0);
  for (uint32_t i = 0; i < 8; ++i) {
    EXPECT_EQ(memory_[1536 + 2 * i], 0u);
    EXPECT_EQ(memory_[1537 + 2 * i], 0x80000000);
  }
  EXPECT_EQ(memory_[1552], 0xdeadbeef);
}

TEST_F(InterposerPm4Test, InterleavedDispatchExecutesDirectAndIndirectShaders) {
  drm_amdgpu_info_device device{};
  drm_amdgpu_info info{};
  info.query = AMDGPU_INFO_DEV_INFO;
  info.return_pointer = reinterpret_cast<uint64_t>(&device);
  info.return_size = sizeof(device);
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_AMDGPU_INFO, &info), 0);
  // GFX12: scale the local ID, store a constant, wait for the store, end.
  const uint32_t shader[] = {0x30000082, 0x7e0202ff, 0x12345678, 0xee068000,
                             0x00800000, 0,          0xbfc10000, 0xbfb00000};
  std::memcpy(memory_ + 1152, shader, sizeof(shader));
  const uint64_t code = kAddress + 4608, data = kAddress + 6144, arguments = kAddress + 5120;
  memory_[1280] = memory_[1281] = memory_[1282] = 1;
  for (bool indirect : {false, true}) {
    std::fill_n(memory_ + 1536, 4, 0xabcdef01u);
    std::vector<uint32_t> packet{0xc0037600,
                                 0x207,
                                 2,
                                 1,
                                 1,
                                 0xc0027600,
                                 0x20c,
                                 uint32_t(code >> 8),
                                 uint32_t(code >> 40),
                                 0xc0017600,
                                 0x213,
                                 2u << 1,
                                 0xc0027600,
                                 0x240,
                                 uint32_t(data),
                                 uint32_t(data >> 32)};
    if (indirect) {
      packet.insert(packet.end(), {0xc0021100, 1, uint32_t(arguments), uint32_t(arguments >> 32),
                                   0xc001a802, 0, 0x48005});
    } else {
      packet.insert(packet.end(), {0xc003a702, 1, 1, 1, 0x48005});
    }
    std::memcpy(memory_, packet.data(), packet.size() * 4);
    uint64_t sequence = 0;
    ASSERT_EQ(submit(packet.size(), false, &sequence, AMDGPU_HW_IP_GFX), 0);
    const int rc = wait_output(monotonic_deadline_after(std::chrono::seconds(5)));
    if (device.family != AMDGPU_FAMILY_GC_12_0_0) {
      EXPECT_EQ(rc, -1);
      EXPECT_EQ(errno, EIO);
      EXPECT_EQ(memory_[1536], 0xabcdef01u);
      return;
    }
    ASSERT_EQ(rc, 0);
    EXPECT_EQ(memory_[1536], 0x12345678u);
    EXPECT_EQ(memory_[1537], 0x12345678u);
    EXPECT_EQ(memory_[1538], 0xabcdef01u);
  }
}

TEST_F(InterposerPm4Test, ContextRegisterLoadReadsMemoryAndPreservesAdjacentRegisters) {
  const uint32_t packet[] = {0xc0046900,
                             0x300,
                             11,
                             22,
                             33,
                             44,
                             0xc0039f00,
                             uint32_t(kAddress + 4096),
                             uint32_t(kAddress >> 32),
                             0x301,
                             2,
                             0xc0044000,
                             5u << 8,
                             0xa300,
                             0,
                             uint32_t(kAddress + 6144),
                             uint32_t(kAddress >> 32),
                             0xc0044000,
                             5u << 8,
                             0xa301,
                             0,
                             uint32_t(kAddress + 6148),
                             uint32_t(kAddress >> 32),
                             0xc0044000,
                             5u << 8,
                             0xa302,
                             0,
                             uint32_t(kAddress + 6152),
                             uint32_t(kAddress >> 32),
                             0xc0044000,
                             5u << 8,
                             0xa303,
                             0,
                             uint32_t(kAddress + 6156),
                             uint32_t(kAddress >> 32)};
  memory_[1024] = 55;
  memory_[1025] = 66;
  std::memcpy(memory_, packet, sizeof(packet));
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), false, &sequence, AMDGPU_HW_IP_GFX), 0);
  ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), 0);
  EXPECT_EQ(memory_[1536], 11);
  EXPECT_EQ(memory_[1537], 55);
  EXPECT_EQ(memory_[1538], 66);
  EXPECT_EQ(memory_[1539], 44);
}

TEST_F(InterposerPm4Test, ContextRegisterLoadRejectsRangeOverflow) {
  const uint32_t packet[] = {0xc0039f00, uint32_t(kAddress + 4096), uint32_t(kAddress >> 32),
                             0x1fff, 2};
  std::memcpy(memory_, packet, sizeof(packet));
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), false, &sequence, AMDGPU_HW_IP_GFX), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), -1);
  EXPECT_EQ(errno, EIO);
}

TEST_F(InterposerPm4Test, ContextRegisterLoadsRejectComputeEngine) {
  for (uint32_t opcode : {0x61u, 0x9fu}) {
    SCOPED_TRACE(opcode);
    // A rejected packet faults the queue, so each form gets a fresh context.
    drm_amdgpu_ctx ctx{};
    ctx.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
    ASSERT_EQ(ioctl(drm_, DRM_IOCTL_AMDGPU_CTX, &ctx), 0);
    context_ = ctx.out.alloc.ctx_id;
    const uint32_t packet[] = {0xc0030000 | (opcode << 8),
                               uint32_t(kAddress + 4096),
                               uint32_t(kAddress >> 32),
                               0x300,
                               1,
                               0xc0033700,
                               5u << 8,
                               uint32_t(kAddress + 6144),
                               uint32_t(kAddress >> 32),
                               0x12345678};
    memory_[1536] = 0xabcdef12;
    std::memcpy(memory_, packet, sizeof(packet));
    uint64_t sequence = 0;
    ASSERT_EQ(submit(std::size(packet), false, &sequence), 0);
    EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), -1);
    EXPECT_EQ(errno, EIO);
    EXPECT_EQ(memory_[1536], 0xabcdef12u);
  }
}

TEST_F(InterposerPm4Test, ClearStatePushPopRestoresContextAcrossSubmissions) {
  const uint32_t first[] = {0xc0016900, 0x300,      11,    0xc0017600, 0x240, 55, 0xc0017900, 0x100,
                            66,         0xc0001200, 1,     0xc0016900, 0x300, 22, 0xc0017600, 0x240,
                            77,         0xc0017900, 0x100, 88};
  std::memcpy(memory_, first, sizeof(first));
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(first), false, &sequence, AMDGPU_HW_IP_GFX), 0);
  ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), 0);
  std::vector<uint32_t> second{0xc0001200, 2};
  uint64_t destination = kAddress + 6144;
  for (uint32_t reg : {0xa300u, 0x2e40u, 0xc100u}) {
    second.insert(second.end(), {0xc0044000, 5u << 8, reg, 0, uint32_t(destination),
                                 uint32_t(destination >> 32)});
    destination += 4;
  }
  std::memcpy(memory_, second.data(), second.size() * 4);
  ASSERT_EQ(submit(second.size(), false, &sequence, AMDGPU_HW_IP_GFX), 0);
  ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), 0);
  EXPECT_EQ(memory_[1536], 11u);
  EXPECT_EQ(memory_[1537], 77u);
  EXPECT_EQ(memory_[1538], 88u);
}

TEST_F(InterposerPm4Test, ClearStateResetRestoresContextDefaults) {
  drm_amdgpu_info_device device{};
  drm_amdgpu_info info{};
  info.query = AMDGPU_INFO_DEV_INFO;
  info.return_pointer = reinterpret_cast<uint64_t>(&device);
  info.return_size = sizeof(device);
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_AMDGPU_INFO, &info), 0);
  if (device.family == AMDGPU_FAMILY_GC_12_0_0) {
    GTEST_SKIP() << "GFX12 CLEAR_STATE has only push and pop modes";
  }
  for (uint32_t command : {0u, 3u}) {
    SCOPED_TRACE(command);
    std::vector<uint32_t> packets;
    const auto emit = [&](uint32_t opcode, std::initializer_list<uint32_t> words) {
      packets.push_back(0xc0000000 | ((words.size() - 1) << 16) | (opcode << 8));
      packets.insert(packets.end(), words.begin(), words.end());
    };
    // A zero default, three nonzero defaults, and a gap outside the shadow ranges.
    const uint32_t registers[] = {0, 0xd, 0x81, 0xb5, 0x1e8};
    for (uint32_t reg : registers) {
      emit(0x69, {reg, 99});
    }
    if (command == 0) {
      emit(0x12, {1});
    }
    emit(0x12, {command});
    uint32_t destination = uint32_t(kAddress + 6144);
    const auto read = [&](uint32_t reg) {
      emit(0x40, {5u << 8, 0xa000 + reg, 0, destination, uint32_t(kAddress >> 32)});
      destination += 4;
    };
    for (uint32_t reg : registers) {
      read(reg);
    }
    emit(0x12, {2});
    for (uint32_t reg : registers) {
      read(reg);
    }
    std::memcpy(memory_, packets.data(), packets.size() * 4);
    uint64_t sequence = 0;
    ASSERT_EQ(submit(packets.size(), false, &sequence, AMDGPU_HW_IP_GFX), 0);
    ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), 0);
    const uint32_t expected[] = {0, 0x40004000, 0x80000000, 0x3f800000, 99};
    for (uint32_t i = 0; i < std::size(registers); ++i) {
      EXPECT_EQ(memory_[1536 + i], expected[i]);
      EXPECT_EQ(memory_[1536 + std::size(registers) + i], 99u);
    }
  }
}

TEST_F(InterposerPm4Test, InvalidClearStateFailsBeforeFollowingWrite) {
  drm_amdgpu_info_device device{};
  drm_amdgpu_info info{};
  info.query = AMDGPU_INFO_DEV_INFO;
  info.return_pointer = reinterpret_cast<uint64_t>(&device);
  info.return_size = sizeof(device);
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_AMDGPU_INFO, &info), 0);
  std::vector<std::vector<uint32_t>> invalid{
      {0xc0001200, 4}, {0xc0001200, 0x10}, {0xc0001200, 2}, {0xc0001200, 1, 0xc0001200, 1}};
  if (device.family == AMDGPU_FAMILY_GC_12_0_0) {
    invalid.push_back({0xc0001200, 0});
    invalid.push_back({0xc0001200, 3});
  }
  for (auto packets : invalid) {
    drm_amdgpu_ctx ctx{};
    ctx.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
    ASSERT_EQ(ioctl(drm_, DRM_IOCTL_AMDGPU_CTX, &ctx), 0);
    context_ = ctx.out.alloc.ctx_id;
    packets.insert(packets.end(), {0xc0033700, 5u << 8, uint32_t(kAddress + 6144),
                                   uint32_t(kAddress >> 32), 0x12345678});
    memory_[1536] = 0xabcdef12;
    std::memcpy(memory_, packets.data(), packets.size() * 4);
    uint64_t sequence = 0;
    ASSERT_EQ(submit(packets.size(), false, &sequence, AMDGPU_HW_IP_GFX), 0);
    EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), -1);
    EXPECT_EQ(errno, EIO);
    EXPECT_EQ(memory_[1536], 0xabcdef12u);
  }
}

TEST_F(InterposerPm4Test, ShadowRegisterLoadsUseSparseMemoryOffsets) {
  std::vector<uint32_t> packets;
  const auto emit = [&](uint32_t opcode, std::initializer_list<uint32_t> words) {
    packets.push_back(0xc0000000 | ((words.size() - 1) << 16) | (opcode << 8));
    packets.insert(packets.end(), words.begin(), words.end());
  };
  // Different apertures share the same sparse shadow layout. Reversing the
  // two load ranges distinguishes register offsets from a packed source.
  const std::array<uint32_t, 3> loads{0x5e, 0x5f, 0x61};
  const std::array<uint32_t, 3> sets{0x79, 0x76, 0x69};
  const std::array<uint32_t, 3> bases{0xc000, 0x2c00, 0xa000};
  std::fill(memory_ + 1152, memory_ + 1168, 0xdeadbeef);
  memory_[1152 + 5] = 55;
  memory_[1152 + 6] = 66;
  memory_[1152 + 9] = 99;
  for (size_t i = 0; i < loads.size(); ++i) {
    emit(sets[i], {4, 11, 22, 33, 44, 88, 77});
    emit(loads[i], {uint32_t(kAddress + 4608), uint32_t(kAddress >> 32), 9, 1, 5, 2});
    for (uint32_t reg = 4; reg <= 9; ++reg) {
      emit(0x40, {5u << 8, bases[i] + reg, 0, uint32_t(kAddress + 6144 + (i * 6 + reg - 4) * 4),
                  uint32_t(kAddress >> 32)});
    }
  }
  std::memcpy(memory_, packets.data(), packets.size() * 4);
  uint64_t sequence = 0;
  ASSERT_EQ(submit(packets.size(), false, &sequence, AMDGPU_HW_IP_GFX), 0);
  ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), 0);
  const std::array<uint32_t, 6> expected{11, 55, 66, 44, 88, 99};
  for (size_t i = 0; i < 18; ++i) {
    EXPECT_EQ(memory_[1536 + i], expected[i % 6]) << "result " << i;
  }
}

TEST_F(InterposerPm4Test, MemoryAtomicsApplyIntegerOperationsAtBothWidths) {
  struct Case {
    uint32_t operation;
    uint64_t initial, source, compare, expected;
  };
  const std::array cases{Case{7, 3, 7, 0, 7},
                         Case{8, 3, 7, 3, 7},
                         Case{8, 3, 7, 1, 3},
                         Case{15, UINT64_MAX, 2, 0, 1},
                         Case{16, 0, 1, 0, UINT64_MAX},
                         Case{17, UINT64_MAX, 1, 0, UINT64_MAX},
                         Case{18, UINT64_MAX, 1, 0, 1},
                         Case{19, UINT64_MAX, 1, 0, 1},
                         Case{20, UINT64_MAX, 1, 0, UINT64_MAX},
                         Case{21, 0x5a, 0x3c, 0, 0x18},
                         Case{22, 0x5a, 0x3c, 0, 0x7e},
                         Case{23, 0x5a, 0x3c, 0, 0x66},
                         Case{24, 6, 7, 0, 7},
                         Case{24, 7, 7, 0, 0},
                         Case{24, 9, 7, 0, 0},
                         Case{25, 6, 7, 0, 5},
                         Case{25, 7, 7, 0, 6},
                         Case{25, 9, 7, 0, 7},
                         Case{25, 0, 7, 0, 7}};
  std::vector<uint32_t> packets;
  std::vector<uint64_t> expected;
  for (uint32_t flags : {0u, 0x20u, 0x40u, 0x60u}) {
    for (const auto &test : cases) {
      const size_t index = expected.size();
      const uint64_t target = kAddress + 4608 + index * 16;
      const bool wide = flags & 0x20;
      memory_[1152 + index * 4] = uint32_t(test.initial);
      memory_[1153 + index * 4] = wide ? uint32_t(test.initial >> 32) : 0xdeadbeef;
      memory_[1154 + index * 4] = 0xa5a5a5a5;
      memory_[1155 + index * 4] = 0x5a5a5a5a;
      // Use a nonzero ignored cache policy; both return encodings mutate memory.
      packets.insert(packets.end(),
                     {0xc0071e00, test.operation | flags | (1u << 25), uint32_t(target),
                      uint32_t(target >> 32), uint32_t(test.source), uint32_t(test.source >> 32),
                      uint32_t(test.compare), uint32_t(test.compare >> 32), 0});
      expected.push_back(wide ? test.expected : (0xdeadbeef00000000ull | uint32_t(test.expected)));
    }
  }
  ASSERT_LT(packets.size(), 1024u);
  std::memcpy(memory_, packets.data(), packets.size() * 4);
  uint64_t sequence = 0;
  ASSERT_EQ(submit(packets.size(), false, &sequence), 0);
  ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), 0);
  for (size_t i = 0; i < expected.size(); ++i) {
    const uint64_t result =
        uint64_t{memory_[1152 + i * 4]} | (uint64_t{memory_[1153 + i * 4]} << 32);
    EXPECT_EQ(result, expected[i]) << "atomic case " << i;
    EXPECT_EQ(memory_[1154 + i * 4], 0xa5a5a5a5);
    EXPECT_EQ(memory_[1155 + i * 4], 0x5a5a5a5a);
  }
}

TEST_F(InterposerPm4Test, InvalidMemoryPacketsFailFenceWithoutWritingMemory) {
  const uint32_t low = uint32_t(kAddress + 6144), high = uint32_t(kAddress >> 32);
  const std::vector<std::vector<uint32_t>> packets{
      {0xc0071e00, 15 | (1u << 8), low, high, 1, 0, 0, 0, 0}, // Loop command.
      {0xc0071e00, 15 | (1u << 7), low, high, 1, 0, 0, 0, 0}, // Reserved control.
      {0xc0071e00, 15, low, high, 1, 0, 0, 0, 1u << 13},      // Reserved interval.
      {0xc0071e00, 9, low, high, 1, 0, 0, 0, 0},              // Unimplemented TC operation.
      {0xc0071e00, 15, low + 1, high, 1, 0, 0, 0, 0},         // Unaligned 32-bit.
      {0xc0071e00, 47, low + 4, high, 1, 0, 0, 0, 0},         // Unaligned 64-bit.
      {0xc0071e00, 15, low + 0x100000, high, 1, 0, 0, 0, 0},  // Unmapped.
      {0xc0061e00, 15, low, high, 1, 0, 0, 0},                // Short atomic.
      {0xc0025e00, low, high, 1},                             // Unpaired load range.
      {0xc0035e00, low + 1, high, 0, 1},                      // Unaligned shadow address.
      {0xc0035e00, low, high | 0x10000, 0, 1},                // Reserved address bits.
      {0xc0035e00, low, high, 0, 0},                          // Empty range.
      {0xc0035e00, low, high, 0x3fff, 2},                     // UCONFIG overflow.
      {0xc0035f00, low, high, 0x3ff, 2},                      // SH overflow.
      {0xc0036100, low, high, 0x1fff, 2},                     // CONTEXT overflow.
      {0xc0025100, 0x2000, 0xffffffff, 1},                    // RMW outside context aperture.
      {0xc0015100, 0, 0xffffffff},                            // Short RMW packet.
      {0xc0035d00, 0x10, uint32_t(kAddress), high, 1},        // Reserved prefetch control.
      {0xc0035d00, 7, low, high, 1},                          // Unaligned prefetch address.
      {0xc0035d00, 7, uint32_t(kAddress), high, 0x4000},      // Reserved page count.
      {0xc0019b00, 0x20000240, 1},                      // Interleave index on another register.
      {0xc0029b00, 0x2000022f, 1, 2},                   // Interleave index over multiple registers.
      {0xc0024600, 0x180f, low, high},                  // Reserved streamout query control.
      {0xc0024600, 0x80f, low + 4, high},               // Unaligned query destination.
      {0xc0024600, 0x80f, low + 0x100000, high},        // Unmapped query destination.
      {0xc004c300, low, high, 4, low + 32, high},       // Reserved stream selection.
      {0xc004c300, low + 4, high, 0, low + 32, high},   // Unaligned control buffer.
      {0xc004c300, low, high, 0, low + 36, high},       // Unaligned query destination.
      {0xc004c300, low + 0x100000, high, 0, low, high}, // Unmapped control buffer.
      {0xc004c300, low, high, 0, low + 0x100000, high}, // Unmapped query destination.
      {0xc003c300, low, high, 0, low + 32},             // Missing destination high word.
      {0xc0035e00, low + 0x100000, high, 0, 1}};        // Unmapped load.
  for (size_t i = 0; i < packets.size(); ++i) {
    SCOPED_TRACE(i);
    // A fault retires the queue. Each malformed packet gets a fresh context.
    drm_amdgpu_ctx ctx{};
    ctx.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
    ASSERT_EQ(ioctl(drm_, DRM_IOCTL_AMDGPU_CTX, &ctx), 0);
    context_ = ctx.out.alloc.ctx_id;
    memory_[1536] = 0xabcdef12;
    memory_[1537] = 0x34567890;
    std::memcpy(memory_, packets[i].data(), packets[i].size() * 4);
    uint64_t sequence = 0;
    ASSERT_EQ(submit(packets[i].size(), false, &sequence, AMDGPU_HW_IP_GFX), 0);
    EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), -1);
    EXPECT_EQ(errno, EIO);
    EXPECT_EQ(memory_[1536], 0xabcdef12);
    EXPECT_EQ(memory_[1537], 0x34567890);
  }
}

TEST_F(InterposerPm4Test, MalformedPackedGraphicsRegistersFailFence) {
  const uint32_t packet[] = {0xc003b900, 4, 0x03010300, 0x11111111, 0x22222222};
  std::memcpy(memory_, packet, sizeof(packet));
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), false, &sequence, AMDGPU_HW_IP_GFX), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), -1);
  EXPECT_EQ(errno, EIO);
}

TEST_F(InterposerPm4Test, DependencyDefersMemoryWriteAndCompletion) {
  // WRITE_DATA to the second page, then a header-only NOP.
  const uint32_t packet[] = {0xc0033700,
                             5u << 8,
                             static_cast<uint32_t>(kAddress + 4096),
                             static_cast<uint32_t>(kAddress >> 32),
                             0x12345678,
                             0xffff1000};
  std::memcpy(memory_, packet, sizeof(packet));
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), true, &sequence), 0);
  ASSERT_NE(sequence, 0u);
  EXPECT_EQ(wait_output(0), -1);
  EXPECT_EQ(errno, ETIME);
  EXPECT_EQ(memory_[1024], 0u);
  drm_syncobj_array signal{};
  signal.handles = reinterpret_cast<uint64_t>(&input_);
  signal.count_handles = 1;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_SIGNAL, &signal), 0);
  ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), 0);
  EXPECT_EQ(memory_[1024], 0x12345678u);
  uint64_t user_fence = 0;
  std::memcpy(&user_fence, memory_ + 1026, sizeof(user_fence));
  EXPECT_EQ(user_fence, sequence);
}

TEST_F(InterposerPm4Test, MalformedPacketFailsCompletion) {
  memory_[0] = 0xc0033700; // Payload is absent.
  uint64_t sequence = 0;
  ASSERT_EQ(submit(1, false, &sequence), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), -1);
  EXPECT_EQ(errno, EIO);
  EXPECT_EQ(memory_[1024], 0u);
}

TEST_F(InterposerPm4Test, FaultedQueueRejectsNewSubmission) {
  memory_[0] = 0xc0033700;
  uint64_t sequence = 0;
  ASSERT_EQ(submit(1, false, &sequence), 0);
  ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), -1);
  ASSERT_EQ(errno, EIO);
  memory_[0] = 0xffff1000;
  // Rejected submissions must not retire the last accepted, failed fence.
  for (unsigned attempt = 0; attempt < 65; ++attempt) {
    uint64_t rejected_sequence = 0;
    ASSERT_EQ(submit(1, false, &rejected_sequence), -1);
    ASSERT_EQ(errno, EIO);
  }
  uint64_t busy = 0;
  EXPECT_EQ(query_submission(sequence, 0, &busy), -1);
  EXPECT_EQ(errno, EIO);
  EXPECT_EQ(query_submission(UINT64_MAX, 0, &busy), -1);
  EXPECT_EQ(errno, EIO);
  EXPECT_EQ(query_submission(sequence + 1, 0, &busy), -1);
  EXPECT_EQ(errno, EINVAL);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), -1);
  EXPECT_EQ(errno, EIO);
}

TEST_F(InterposerPm4Test, UnmappedWaitFailsCompletion) {
  const uint32_t packet[] = {0xc0053c00, 0x13, 0x00100000, 6, 0, 0xffffffff, 4};
  std::memcpy(memory_, packet, sizeof(packet));
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), false, &sequence), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), -1);
  EXPECT_EQ(errno, EIO);
}

TEST_F(InterposerPm4Test, UnmappedIndirectDispatchFailsCompletion) {
  const uint32_t packet[] = {0xc0021600, 0x00100000, 6, 0};
  std::memcpy(memory_, packet, sizeof(packet));
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), false, &sequence), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), -1);
  EXPECT_EQ(errno, EIO);
}

TEST_F(InterposerPm4Test, ClosedBufferSurvivesQueuedSubmissions) {
  const uint32_t packet[] = {0xc0033700, 5u << 8, static_cast<uint32_t>(kAddress + 4096),
                             static_cast<uint32_t>(kAddress >> 32), 0x12345678};
  std::memcpy(memory_, packet, sizeof(packet));
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), true, &sequence), 0);
  ASSERT_EQ(submit(std::size(packet), true, &sequence), 0);
  ASSERT_EQ(gem_close(drm_, bo_), 0);
  drm_amdgpu_gem_mmap mapping{};
  mapping.in.handle = bo_;
  EXPECT_EQ(ioctl(drm_, DRM_IOCTL_AMDGPU_GEM_MMAP, &mapping), -1);
  EXPECT_EQ(errno, ENOENT);
  bo_ = 0;
  drm_syncobj_array signal{};
  signal.handles = reinterpret_cast<uint64_t>(&input_);
  signal.count_handles = 1;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_SIGNAL, &signal), 0);
  ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), 0);
  EXPECT_EQ(memory_[1024], 0x12345678u);
  uint64_t user_fence = 0;
  std::memcpy(&user_fence, memory_ + 1026, sizeof(user_fence));
  EXPECT_EQ(user_fence, sequence);
}

TEST_F(InterposerPm4Test, CompletionRacingWaitDoesNotLoseWakeup) {
  memory_[0] = 0xffff1000;
  for (unsigned i = 0; i < 100; ++i) {
    uint64_t sequence = 0;
    ASSERT_EQ(submit(1, false, &sequence), 0);
    ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(1))), 0);
  }
}

TEST_F(InterposerPm4Test, UnmappedScratchFailsFence) {
  const uint32_t packet[] = {
      0xc0037600, 0x207,      1,          1,
      1,          0xc0027600, 0x20c,      static_cast<uint32_t>((kAddress + 4096) >> 8),
      0,          0xc0047600, 0x210,      static_cast<uint32_t>((kAddress + 0x100000) >> 8),
      0,          0,          1,          0xc0017600,
      0x218,      0x1001,     0xc0031500, 1,
      1,          1,          0x8001};
  memory_[1024] = 0xbfb00000;
  std::memcpy(memory_, packet, sizeof(packet));
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), false, &sequence), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::milliseconds(500))), -1);
  EXPECT_EQ(errno, EIO);
}

TEST_F(InterposerPm4Test, InsufficientScratchFailsFence) {
  const uint32_t packet[] = {
      0xc0037600, 0x207,      1024,       1,
      1,          0xc0027600, 0x20c,      static_cast<uint32_t>((kAddress + 4096) >> 8),
      0,          0xc0047600, 0x210,      static_cast<uint32_t>((kAddress + 6144) >> 8),
      0,          0,          1,          0xc0017600,
      0x218,      0x1001,     0xc0031500, 1,
      1,          1,          0x8001};
  memory_[1024] = 0xbfb00000;
  std::memcpy(memory_, packet, sizeof(packet));
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), false, &sequence), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::milliseconds(500))), -1);
  EXPECT_EQ(errno, EIO);
}

TEST_F(InterposerPm4Test, GraphicsQueueAcceptsBufferOwnershipFlushEvents) {
  const uint32_t packet[] = {0xc0004600, 44, 0xc0004600, 46, 0xc0004600, 38, 0xc0004600, 49};
  std::memcpy(memory_, packet, sizeof(packet));
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), false, &sequence, AMDGPU_HW_IP_GFX), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(2))), 0);
}

TEST_F(InterposerPm4Test, ComputeQueueAcceptsPipelineStatisticsControls) {
  const uint32_t packet[] = {0xc0004600, 23, 0xc0004600, 24, 0xc0004600, 25, 0xc0004600, 26};
  std::memcpy(memory_, packet, sizeof(packet));
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), false, &sequence), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(2))), 0);
}

TEST_F(InterposerPm4Test, MergedSyncFilesRetainPendingFenceAcrossDupAndImport) {
  memory_[0] = 0xffff1000;
  uint64_t sequence = 0;
  ASSERT_EQ(submit(1, true, &sequence), 0);
  drm_syncobj_handle pending{};
  pending.handle = output_;
  pending.flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &pending), 0);
  const int duplicate = fcntl(pending.fd, F_DUPFD_CLOEXEC, 0);
  ASSERT_GE(duplicate, 0);
  ASSERT_EQ(close(pending.fd), 0);
  drm_syncobj_create ready{};
  ready.flags = DRM_SYNCOBJ_CREATE_SIGNALED;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_CREATE, &ready), 0);
  drm_syncobj_handle ready_file{};
  ready_file.handle = ready.handle;
  ready_file.flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &ready_file), 0);
  sync_merge_data merge{};
  merge.fd2 = ready_file.fd;
  ASSERT_EQ(ioctl(duplicate, SYNC_IOC_MERGE, &merge), 0);
  ASSERT_EQ(close(duplicate), 0);
  ASSERT_EQ(close(ready_file.fd), 0);
  const int other = open_drm_render();
  ASSERT_GE(other, 0);
  drm_syncobj_create target{};
  ASSERT_EQ(ioctl(other, DRM_IOCTL_SYNCOBJ_CREATE, &target), 0);
  drm_syncobj_handle imported{};
  imported.handle = target.handle;
  imported.fd = merge.fence;
  imported.flags = DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE;
  ASSERT_EQ(ioctl(other, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &imported), 0);
  pollfd poll_fence{merge.fence, POLLIN, 0};
  EXPECT_EQ(poll(&poll_fence, 1, 0), 0);
  drm_syncobj_wait wait{};
  wait.handles = reinterpret_cast<uint64_t>(&target.handle);
  wait.count_handles = 1;
  EXPECT_EQ(ioctl(other, DRM_IOCTL_SYNCOBJ_WAIT, &wait), -1);
  EXPECT_EQ(errno, ETIME);
  // Replacing the original handle must not complete the exported snapshot.
  drm_syncobj_array signal{};
  signal.handles = reinterpret_cast<uint64_t>(&output_);
  signal.count_handles = 1;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_SIGNAL, &signal), 0);
  EXPECT_EQ(poll(&poll_fence, 1, 0), 0);
  std::thread release([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    drm_syncobj_array signal_input{};
    signal_input.handles = reinterpret_cast<uint64_t>(&input_);
    signal_input.count_handles = 1;
    EXPECT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_SIGNAL, &signal_input), 0);
  });
  wait.timeout_nsec = monotonic_deadline_after(std::chrono::seconds(2));
  EXPECT_EQ(ioctl(other, DRM_IOCTL_SYNCOBJ_WAIT, &wait), 0);
  release.join();
  EXPECT_EQ(poll(&poll_fence, 1, 2000), 1);
  EXPECT_NE(poll_fence.revents & POLLIN, 0);
  EXPECT_EQ(close(merge.fence), 0);
  // The imported fence survives the last export fd.
  wait.timeout_nsec = 0;
  EXPECT_EQ(ioctl(other, DRM_IOCTL_SYNCOBJ_WAIT, &wait), 0);
  EXPECT_EQ(close(other), 0);
}

TEST_F(InterposerPm4Test, TimelineSignalDoesNotCompleteSharedJobFence) {
  memory_[0] = 0xffff1000;
  uint64_t sequence = 0;
  ASSERT_EQ(submit(1, true, &sequence), 0);
  drm_syncobj_create target{};
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_CREATE, &target), 0);
  drm_syncobj_transfer transfer{};
  transfer.src_handle = output_;
  transfer.dst_handle = target.handle;
  transfer.dst_point = 1;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_TRANSFER, &transfer), 0);
  uint64_t point = 2;
  drm_syncobj_timeline_array signal{};
  signal.handles = reinterpret_cast<uint64_t>(&target.handle);
  signal.points = reinterpret_cast<uint64_t>(&point);
  signal.count_handles = 1;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL, &signal), 0);
  errno = 0;
  EXPECT_EQ(wait_output(0), -1);
  EXPECT_EQ(errno, ETIME);
  EXPECT_EQ(memory_[1026], 0u);
  drm_syncobj_timeline_wait wait{};
  wait.handles = reinterpret_cast<uint64_t>(&target.handle);
  wait.points = reinterpret_cast<uint64_t>(&point);
  wait.count_handles = 1;
  errno = 0;
  EXPECT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), -1);
  EXPECT_EQ(errno, ETIME);
  drm_syncobj_array release{};
  release.handles = reinterpret_cast<uint64_t>(&input_);
  release.count_handles = 1;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_SIGNAL, &release), 0);
  ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(2))), 0);
  drm_syncobj_destroy destroy{};
  destroy.handle = target.handle;
  EXPECT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);
}

TEST_F(InterposerPm4Test, TimelineTransferRetainsPendingPredecessor) {
  memory_[0] = 0xffff1000;
  uint64_t sequence = 0;
  ASSERT_EQ(submit(1, true, &sequence), 0);
  drm_syncobj_create timeline{}, ready{};
  ready.flags = DRM_SYNCOBJ_CREATE_SIGNALED;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_CREATE, &timeline), 0);
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_CREATE, &ready), 0);
  drm_syncobj_transfer transfer{};
  transfer.src_handle = output_;
  transfer.dst_handle = timeline.handle;
  transfer.dst_point = 1;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_TRANSFER, &transfer), 0);
  transfer.src_handle = ready.handle;
  transfer.dst_point = 2;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_TRANSFER, &transfer), 0);
  uint64_t point = 2;
  drm_syncobj_timeline_wait wait{};
  wait.handles = reinterpret_cast<uint64_t>(&timeline.handle);
  wait.points = reinterpret_cast<uint64_t>(&point);
  wait.count_handles = 1;
  errno = 0;
  EXPECT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), -1);
  EXPECT_EQ(errno, ETIME);
  EXPECT_EQ(wait_output(0), -1);
  EXPECT_EQ(errno, ETIME);
  uint64_t current = 999;
  drm_syncobj_timeline_array query{};
  query.handles = reinterpret_cast<uint64_t>(&timeline.handle);
  query.points = reinterpret_cast<uint64_t>(&current);
  query.count_handles = 1;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_QUERY, &query), 0);
  EXPECT_EQ(current, 0u);
  drm_syncobj_array signal{};
  signal.handles = reinterpret_cast<uint64_t>(&input_);
  signal.count_handles = 1;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_SIGNAL, &signal), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(2))), 0);
  wait.timeout_nsec = monotonic_deadline_after(std::chrono::seconds(2));
  EXPECT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), 0);
  for (uint32_t handle : {timeline.handle, ready.handle}) {
    drm_syncobj_destroy destroy{};
    destroy.handle = handle;
    EXPECT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);
  }
}

TEST_F(InterposerPm4Test, TimelineSubmissionWaitsForEarlierQueue) {
  memory_[0] = 0xffff1000;
  uint64_t sequence = 0;
  ASSERT_EQ(submit(1, true, &sequence, AMDGPU_HW_IP_COMPUTE, 1), 0);
  ASSERT_EQ(submit(1, false, &sequence, AMDGPU_HW_IP_GFX, 2), 0);
  // The second queue must retire independently before testing the timeline.
  uint64_t completed = 0;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  do {
    std::memcpy(&completed, memory_ + 1026, sizeof(completed));
    if (completed == sequence) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  } while (std::chrono::steady_clock::now() < deadline);
  EXPECT_EQ(completed, sequence);
  uint64_t point = 2;
  drm_syncobj_timeline_wait wait{};
  wait.handles = reinterpret_cast<uint64_t>(&output_);
  wait.points = reinterpret_cast<uint64_t>(&point);
  wait.count_handles = 1;
  errno = 0;
  EXPECT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), -1);
  EXPECT_EQ(errno, ETIME);
  drm_syncobj_array release{};
  release.handles = reinterpret_cast<uint64_t>(&input_);
  release.count_handles = 1;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_SIGNAL, &release), 0);
  wait.timeout_nsec = monotonic_deadline_after(std::chrono::seconds(2));
  EXPECT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), 0);
}

TEST_F(InterposerPm4Test, RepeatedTimelineTransfersVisitSharedDependenciesOnce) {
  memory_[0] = 0xffff1000;
  std::array<uint32_t, 2> timelines{};
  uint64_t sequence = 0;
  for (uint32_t i = 0; i < timelines.size(); ++i) {
    drm_syncobj_create create{};
    ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_CREATE, &create), 0);
    timelines[i] = create.handle;
    ASSERT_EQ(submit(1, true, &sequence, i ? AMDGPU_HW_IP_GFX : AMDGPU_HW_IP_COMPUTE), 0);
    drm_syncobj_transfer transfer{};
    transfer.src_handle = output_;
    transfer.dst_handle = timelines[i];
    transfer.dst_point = 1;
    ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_TRANSFER, &transfer), 0);
  }
  for (uint64_t point = 2; point <= 256; ++point) {
    for (uint32_t i = 0; i < timelines.size(); ++i) {
      drm_syncobj_transfer transfer{};
      transfer.src_handle = timelines[i];
      transfer.dst_handle = timelines[1 - i];
      transfer.dst_point = point;
      ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_TRANSFER, &transfer), 0);
    }
  }
  uint64_t point = 256;
  drm_syncobj_timeline_wait wait{};
  wait.handles = reinterpret_cast<uint64_t>(&timelines[0]);
  wait.points = reinterpret_cast<uint64_t>(&point);
  wait.count_handles = 1;
  errno = 0;
  EXPECT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), -1);
  EXPECT_EQ(errno, ETIME);
  drm_syncobj_array release{};
  release.handles = reinterpret_cast<uint64_t>(&input_);
  release.count_handles = 1;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_SIGNAL, &release), 0);
  wait.timeout_nsec = monotonic_deadline_after(std::chrono::seconds(2));
  EXPECT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), 0);
  drm_syncobj_timeline_array query{};
  uint64_t completed_point = 0;
  query.handles = reinterpret_cast<uint64_t>(&timelines[0]);
  query.points = reinterpret_cast<uint64_t>(&completed_point);
  query.count_handles = 1;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_QUERY, &query), 0);
  EXPECT_EQ(completed_point, 256u);
  // Querying the completed timeline may retire old map entries. Earlier waits
  // must still resolve through the retained completed boundary.
  point = 1;
  wait.timeout_nsec = 0;
  EXPECT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), 0);
  for (uint32_t handle : timelines) {
    drm_syncobj_destroy destroy{};
    destroy.handle = handle;
    EXPECT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);
  }
}

TEST_F(InterposerPm4Test, ThreadDimensionsMaskPartialGroupsForDirectAndIndirectDispatch) {
  drm_amdgpu_info_device device{};
  drm_amdgpu_info info{};
  info.query = AMDGPU_INFO_DEV_INFO;
  info.return_pointer = reinterpret_cast<uint64_t>(&device);
  info.return_size = sizeof(device);
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_AMDGPU_INFO, &info), 0);
  // Every active invocation atomically increments one shared counter.
  const uint32_t gfx11[] = {0x7e000280, 0x7e020281, 0xdcd60000, 0x00000100,
                            0xbf8903f7, 0xbc7c0000, 0xbfb00000};
  const uint32_t gfx12[] = {0x7e000280, 0x7e020281, 0xee0d4000, 0x00800000,
                            0,          0xbfc10000, 0xbfb00000};
  const bool is_gfx12 = device.family == AMDGPU_FAMILY_GC_12_0_0;
  std::memcpy(memory_ + 1152, is_gfx12 ? gfx12 : gfx11, sizeof(gfx11));
  const uint64_t code = kAddress + 4608, data = kAddress + 6144, arguments = kAddress + 5120;
  for (bool indirect : {false, true}) {
    for (uint32_t x : {0u, 1u, 64u, 70u}) {
      SCOPED_TRACE(testing::Message() << "indirect=" << indirect << " x=" << x);
      memory_[1536] = 10;
      memory_[1280] = x;
      memory_[1281] = memory_[1282] = 3;
      std::vector<uint32_t> packet{0xc0037600,
                                   0x207,
                                   64,
                                   2,
                                   2,
                                   0xc0027600,
                                   0x20c,
                                   uint32_t(code >> 8),
                                   uint32_t(code >> 40),
                                   0xc0017600,
                                   0x213,
                                   2u << 1,
                                   0xc0027600,
                                   0x240,
                                   uint32_t(data),
                                   uint32_t(data >> 32)};
      if (indirect) {
        packet.insert(packet.end(),
                      {0xc0021600, uint32_t(arguments), uint32_t(arguments >> 32), 0x8025});
      } else {
        packet.insert(packet.end(), {0xc0031500, x, 3, 3, 0x8025});
      }
      std::memcpy(memory_, packet.data(), packet.size() * 4);
      uint64_t sequence = 0;
      ASSERT_EQ(submit(packet.size(), false, &sequence), 0);
      ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), 0);
      EXPECT_EQ(memory_[1536], 10 + x * 9);
    }
  }
}

TEST_F(InterposerPm4Test, GridProductOverflowFailsFence) {
  const uint64_t code = kAddress + 4096;
  const uint32_t packet[] = {0xc0037600,
                             0x207,
                             1,
                             1,
                             1,
                             0xc0027600,
                             0x20c,
                             uint32_t(code >> 8),
                             uint32_t(code >> 40),
                             0xc0031500,
                             1u << 22,
                             1u << 22,
                             1u << 22,
                             1u | (1u << 15)};
  std::memcpy(memory_, packet, sizeof(packet));
  memory_[1024] = 0xbfb00000;
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), false, &sequence), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(2))), -1);
  EXPECT_EQ(errno, EIO);
}

TEST_F(InterposerPm4Test, IndirectBranchFetchesHighVaShader) {
  constexpr uint64_t page = 0xffff800012345000ull;
  drm_amdgpu_gem_va va{};
  va.handle = bo_;
  va.operation = AMDGPU_VA_OP_MAP;
  va.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_EXECUTABLE;
  va.va_address = page;
  va.offset_in_bo = 4096;
  va.map_size = 4096;
  ASSERT_EQ(ioctl(drm_, DRM_AMDGPU_GEM_VA_request(), &va), 0);

  // Enter at page + 512. GETPC, AND and SETPC jump back to ENDPGM at the
  // start of the page. The GFX9 profiles use wave64 and different opcodes.
  drm_amdgpu_info_device device{};
  ASSERT_TRUE(query_drm_device_info(drm_, &device));
  const bool gfx9 = device.wave_front_size == 64;
  constexpr uint32_t gfx9_branch[] = {0xbe801c00, 0x8600ff00, 0xfffff000, 0xbe801d00};
  constexpr uint32_t gfx11_branch[] = {0xbe804700, 0x8b00ff00, 0xfffff000, 0xbe804800};
  memory_[1024] = gfx9 ? 0xbf810000 : 0xbfb00000;
  std::memcpy(memory_ + 1152, gfx9 ? gfx9_branch : gfx11_branch, sizeof(gfx9_branch));
  constexpr uint64_t code = page + 512;
  const uint32_t packet[] = {
      0xc0037600,           0x207,      1, 1, 1, 0xc0027600,         0x20c, uint32_t(code >> 8),
      uint32_t(code >> 40), 0xc0031500, 1, 1, 1, gfx9 ? 1u : 0x8001u};
  std::memcpy(memory_, packet, sizeof(packet));
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), false, &sequence), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(2))), 0);
}

TEST_F(InterposerPm4Test, UnmappedShaderFailsFence) {
  const uint64_t code = kAddress + 0x100000;
  const uint32_t packet[] = {
      0xc0037600,           0x207,      1, 1, 1, 0xc0027600, 0x20c, uint32_t(code >> 8),
      uint32_t(code >> 40), 0xc0031500, 1, 1, 1, 0x8001};
  std::memcpy(memory_, packet, sizeof(packet));
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), false, &sequence), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::milliseconds(500))), -1);
  EXPECT_EQ(errno, EIO);
}

TEST_F(InterposerPm4Test, OversizedLdsFailsFence) {
  const uint64_t code = kAddress + 4096;
  const uint32_t packet[] = {0xc0037600,
                             0x207,
                             1,
                             1,
                             1,
                             0xc0027600,
                             0x20c,
                             uint32_t(code >> 8),
                             uint32_t(code >> 40),
                             0xc0017600,
                             0x213,
                             511u << 15,
                             0xc0031500,
                             1,
                             1,
                             1,
                             0x8001};
  std::memcpy(memory_, packet, sizeof(packet));
  memory_[1024] = 0xbfb00000;
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), false, &sequence), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::milliseconds(500))), -1);
  EXPECT_EQ(errno, EIO);
}

TEST_F(InterposerPm4Test, FailedDependencyFailsFenceWithoutExecutingCommands) {
  memory_[0] = 0xc0033700;
  uint64_t sequence = 0;
  ASSERT_EQ(submit(1, false, &sequence), 0);
  ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), -1);
  ASSERT_EQ(errno, EIO);
  drm_syncobj_transfer transfer{};
  transfer.src_handle = output_;
  transfer.dst_handle = input_;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_TRANSFER, &transfer), 0);
  const std::array packet{0xc0033700u, 0x100u, uint32_t(kAddress + 4096),
                          uint32_t((kAddress + 4096) >> 32), 0xdeadbeefu};
  std::memcpy(memory_, packet.data(), sizeof(packet));
  ASSERT_EQ(submit(packet.size(), true, &sequence, AMDGPU_HW_IP_GFX), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), -1);
  EXPECT_EQ(errno, EIO);
  EXPECT_EQ(memory_[1024], 0u);
  EXPECT_EQ(memory_[1026], 0u);
}

TEST_F(InterposerPm4Test, FailedFenceIsStillAvailable) {
  memory_[0] = 0xc0033700;
  uint64_t sequence = 0;
  ASSERT_EQ(submit(1, false, &sequence), 0);
  ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), -1);
  ASSERT_EQ(errno, EIO);
  uint64_t point = 0;
  drm_syncobj_timeline_wait wait{};
  wait.handles = reinterpret_cast<uint64_t>(&output_);
  wait.points = reinterpret_cast<uint64_t>(&point);
  wait.count_handles = 1;
  wait.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE;
  EXPECT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), 0);
}

TEST_F(InterposerPm4Test, MappedScalarLoadSucceeds) {
  ASSERT_EQ(submit_load_shader(false, true), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(2))), 0);
}

TEST_F(InterposerPm4Test, UnmappedScalarLoadFailsFence) {
  ASSERT_EQ(submit_load_shader(false, false), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(2))), -1);
  EXPECT_EQ(errno, EIO);
}

TEST_F(InterposerPm4Test, MappedVectorLoadSucceeds) {
  ASSERT_EQ(submit_load_shader(true, true), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(2))), 0);
}

TEST_F(InterposerPm4Test, UnmappedVectorLoadFailsFence) {
  ASSERT_EQ(submit_load_shader(true, false), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(2))), -1);
  EXPECT_EQ(errno, EIO);
}

TEST_F(InterposerPm4Test, PrivateDescriptorsSurviveDup2Replacement) {
  check_private_descriptors(false);
}

TEST_F(InterposerPm4Test, PrivateSourcesCannotEscapeDuringDup) {
  check_private_descriptors(false, true);
}

TEST_F(InterposerPm4Test, PrivateDescriptorsSurviveDup3Replacement) {
  check_private_descriptors(true);
}

TEST_F(InterposerPm4Test, CyclicNestedIndirectBufferFailsFence) {
  const uint32_t packet[] = {0xc0023f00, uint32_t(kAddress), uint32_t(kAddress >> 32),
                             4u | (1u << 23)};
  std::memcpy(memory_, packet, sizeof(packet));
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), false, &sequence), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(2))), -1);
  EXPECT_EQ(errno, EIO);
}

TEST_F(InterposerPm4Test, CyclicChainedIndirectBufferFailsFence) {
  const uint32_t packet[] = {0xc0023f00, uint32_t(kAddress), uint32_t(kAddress >> 32),
                             4u | (1u << 20) | (1u << 23)};
  std::memcpy(memory_, packet, sizeof(packet));
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), false, &sequence), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(2))), -1);
  EXPECT_EQ(errno, EIO);
}

TEST_F(InterposerPm4Test, ExcessiveIndirectNestingFailsFence) {
  for (uint32_t i = 0; i < 65; ++i) {
    const auto next = kAddress + (i + 1) * 16;
    const uint32_t packet[] = {0xc0023f00, uint32_t(next), uint32_t(next >> 32), 4u | (1u << 23)};
    std::memcpy(memory_ + i * 4, packet, sizeof(packet));
  }
  memory_[65 * 4] = 0xffff1000;
  uint64_t sequence = 0;
  ASSERT_EQ(submit(4, false, &sequence), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(2))), -1);
  EXPECT_EQ(errno, EIO);
}

TEST_F(InterposerPm4Test, FreeContextCancelsPendingWorkAndRejectsFurtherSubmissions) {
  memory_[0] = 0xffff1000;
  uint64_t sequence = 0;
  ASSERT_EQ(submit(1, true, &sequence), 0);
  drm_amdgpu_ctx ctx{};
  ctx.in.op = AMDGPU_CTX_OP_FREE_CTX;
  ctx.in.ctx_id = context_;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_AMDGPU_CTX, &ctx), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(2))), -1);
  EXPECT_EQ(errno, EIO);
  EXPECT_EQ(submit(1, false, &sequence), -1);
  EXPECT_EQ(errno, EINVAL);
  // A new context can reuse the file and backing without inheriting a failed queue.
  ctx = {};
  ctx.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_AMDGPU_CTX, &ctx), 0);
  context_ = ctx.out.alloc.ctx_id;
  ASSERT_EQ(submit(1, false, &sequence), 0);
  EXPECT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(2))), 0);
}

TEST_F(InterposerPm4Test, FinalRenderCloseCancelsPendingWorkWhileKfdRemainsOpen) {
  memory_[0] = 0xffff1000;
  uint64_t sequence = 0;
  ASSERT_EQ(submit(1, true, &sequence), 0);
  drm_syncobj_handle pending{};
  pending.handle = output_;
  pending.flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &pending), 0);
  ASSERT_EQ(close(drm_), 0);
  drm_ = -1;
  bo_ = 0;
  pollfd poll_fd{pending.fd, POLLIN, 0};
  ASSERT_EQ(poll(&poll_fd, 1, 2000), 1);
  const int observer = open_drm_render();
  ASSERT_GE(observer, 0);
  drm_syncobj_create created{};
  ASSERT_EQ(ioctl(observer, DRM_IOCTL_SYNCOBJ_CREATE, &created), 0);
  drm_syncobj_handle imported{};
  imported.handle = created.handle;
  imported.fd = pending.fd;
  imported.flags = DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE;
  ASSERT_EQ(ioctl(observer, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &imported), 0);
  drm_syncobj_wait wait{};
  wait.handles = reinterpret_cast<uint64_t>(&created.handle);
  wait.count_handles = 1;
  wait.timeout_nsec = monotonic_deadline_after(std::chrono::seconds(2));
  EXPECT_EQ(ioctl(observer, DRM_IOCTL_SYNCOBJ_WAIT, &wait), -1);
  EXPECT_EQ(errno, EIO);
  EXPECT_EQ(close(observer), 0);
  EXPECT_TRUE(kfd_version_ok(kfd_));
  EXPECT_EQ(close(pending.fd), 0);
}

TEST_F(InterposerPm4Test, ChainedIndirectBufferDoesNotReturn) {
  const uint64_t next = kAddress + 256;
  const uint64_t dest = kAddress + 4096;
  const uint32_t packet[] = {
      0xc0023f00, uint32_t(next), uint32_t(next >> 32), 1u | (1u << 20) | (1u << 23),
      0xc0033700, 5u << 8,        uint32_t(dest),       uint32_t(dest >> 32),
      0x12345678};
  std::memcpy(memory_, packet, sizeof(packet));
  memory_[64] = 0xffff1000;
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), false, &sequence), 0);
  ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(2))), 0);
  EXPECT_EQ(memory_[1024], 0u);
}

TEST_F(InterposerPm4Test, NestedIndirectBufferReturns) {
  const uint64_t next = kAddress + 256;
  const uint64_t dest = kAddress + 4096;
  const uint32_t packet[] = {0xc0023f00,      uint32_t(next),       uint32_t(next >> 32),
                             1u | (1u << 23), 0xc0033700,           5u << 8,
                             uint32_t(dest),  uint32_t(dest >> 32), 0x12345678};
  std::memcpy(memory_, packet, sizeof(packet));
  memory_[64] = 0xffff1000;
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), false, &sequence), 0);
  ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(2))), 0);
  EXPECT_EQ(memory_[1024], 0x12345678u);
}

TEST_F(InterposerPm4Test, SparseReplacementPreservesResidentTail) {
  constexpr uint64_t base = kAddress + 0x100000;
  const auto request = DRM_AMDGPU_GEM_VA_request();
  drm_amdgpu_gem_va update{};
  update.operation = AMDGPU_VA_OP_MAP;
  update.flags = AMDGPU_VM_PAGE_PRT;
  update.va_address = base;
  update.map_size = 4 * 4096;
  ASSERT_EQ(ioctl(drm_, request, &update), 0);
  update.operation = AMDGPU_VA_OP_REPLACE;
  update.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  update.handle = bo_;
  update.map_size = 1;
  EXPECT_EQ(ioctl(drm_, request, &update), -1);
  EXPECT_EQ(errno, EINVAL);
  update.map_size = 4096;
  update.offset_in_bo = 1;
  EXPECT_EQ(ioctl(drm_, request, &update), -1);
  EXPECT_EQ(errno, EINVAL);
  update.offset_in_bo = 0;
  update.map_size = 8192;
  ASSERT_EQ(ioctl(drm_, request, &update), 0);
  update.flags = AMDGPU_VM_PAGE_PRT;
  update.handle = 0;
  update.map_size = 4096;
  ASSERT_EQ(ioctl(drm_, request, &update), 0);

  // Unbinding the first page must preserve the second page's BO offset and PTE.
  constexpr uint64_t address = base + 6144;
  const uint32_t packet[] = {0xc0033700, 5u << 8, uint32_t(address), uint32_t(address >> 32),
                             0x12345678};
  std::memcpy(memory_, packet, sizeof(packet));
  uint64_t sequence = 0;
  ASSERT_EQ(submit(std::size(packet), false, &sequence), 0);
  ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), 0);
  EXPECT_EQ(memory_[1536], 0x12345678u);
  update.operation = AMDGPU_VA_OP_CLEAR;
  update.flags = 0;
  update.map_size = 4 * 4096;
  EXPECT_EQ(ioctl(drm_, request, &update), 0);
}

class InterposerPm4FileLimitTest : public InterposerPm4Test {
protected:
  void SetUp() override {
    // File-limit checks do not need the private descriptor replacement probe.
    initialize(false);
  }
  void check_large_fence_mapping(bool token);
};

TEST_F(InterposerPm4FileLimitTest, CompletionSurvivesClosedHandleAndFileLimit) {
  memory_[0] = 0xffff1000;
  // A separate fence BO has no GPU VA mapping to initialize its internal view.
  drm_amdgpu_gem_create create{};
  create.in.bo_size = 8192;
  create.in.domains = AMDGPU_GEM_DOMAIN_GTT;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_AMDGPU_GEM_CREATE, &create), 0);
  const uint32_t fence_handle = create.out.handle;
  drm_amdgpu_gem_mmap mapping{};
  mapping.in.handle = fence_handle;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_AMDGPU_GEM_MMAP, &mapping), 0);
  auto *fence_view = static_cast<uint8_t *>(
      mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, drm_, mapping.out.addr_ptr));
  ASSERT_NE(fence_view, MAP_FAILED);
  rlimit limit{};
  ASSERT_EQ(getrlimit(RLIMIT_FSIZE, &limit), 0);
  limit.rlim_cur = 0;
  ASSERT_EQ(setrlimit(RLIMIT_FSIZE, &limit), 0);
  uint64_t sequence = 0;
  ASSERT_EQ(submit(1, true, &sequence, AMDGPU_HW_IP_COMPUTE, 0, fence_handle), 0);
  ASSERT_EQ(gem_close(drm_, fence_handle), 0);
  ASSERT_EQ(gem_close(drm_, bo_), 0);
  bo_ = 0;
  drm_syncobj_array signal{};
  signal.handles = reinterpret_cast<uint64_t>(&input_);
  signal.count_handles = 1;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_SIGNAL, &signal), 0);
  ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), 0);
  uint64_t observed = 0;
  std::memcpy(&observed, fence_view + 4104, sizeof(observed));
  EXPECT_EQ(munmap(fence_view, 8192), 0);
  EXPECT_EQ(observed, sequence);
  rlimit after{};
  ASSERT_EQ(getrlimit(RLIMIT_FSIZE, &after), 0);
  EXPECT_EQ(after.rlim_cur, limit.rlim_cur);
  EXPECT_EQ(after.rlim_max, limit.rlim_max);
}

void InterposerPm4FileLimitTest::check_large_fence_mapping(bool token) {
  constexpr uint64_t size = uint64_t{1} << 30;
  constexpr rlim_t experiment_headroom = 128ULL << 20;
  const uint64_t page_size = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
  uint64_t pages = 0;
  {
    std::ifstream statm("/proc/self/statm");
    ASSERT_TRUE(statm >> pages);
  }
  rlimit original{};
  ASSERT_EQ(getrlimit(RLIMIT_AS, &original), 0);
  const uint64_t virtual_size = pages * page_size;
  const rlim_t headroom = original.rlim_cur > virtual_size ? original.rlim_cur - virtual_size : 0;
  if (headroom < experiment_headroom + page_size) {
    GTEST_SKIP() << "inherited RLIMIT_AS needs 128 MiB plus the observer page for the experiment";
  }
  if (token) {
    if (headroom < size + 2 * page_size) {
      GTEST_SKIP() << "inherited RLIMIT_AS needs the full token attachment plus observer and "
                      "fence pages for mapping and retry";
    }
    // The keeper has its own address space and may have less headroom than us.
    // Query it through the existing fixture BO before creating the large BO.
    drm_prime_handle prime{};
    prime.handle = bo_;
    prime.flags = DRM_CLOEXEC | DRM_RDWR;
    ASSERT_EQ(ioctl(drm_, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime), 0);
    ucred peer{};
    socklen_t peer_size = sizeof(peer);
    const int result = getsockopt(prime.fd, SOL_SOCKET, SO_PEERCRED, &peer, &peer_size);
    const int error = errno;
    ASSERT_EQ(close(prime.fd), 0);
    ASSERT_EQ(result, 0) << strerror(error);
    ASSERT_GT(peer.pid, 0);
    rlimit keeper_limit{};
    ASSERT_EQ(prlimit(peer.pid, RLIMIT_AS, nullptr, &keeper_limit), 0);
    uint64_t keeper_pages = 0;
    {
      std::ifstream statm("/proc/" + std::to_string(peer.pid) + "/statm");
      ASSERT_TRUE(statm >> keeper_pages);
    }
    const uint64_t keeper_size = keeper_pages * page_size;
    const rlim_t keeper_headroom =
        keeper_limit.rlim_cur > keeper_size ? keeper_limit.rlim_cur - keeper_size : 0;
    if (keeper_headroom < size + 2 * page_size) {
      GTEST_SKIP() << "keeper RLIMIT_AS needs the full token attachment plus allocation records";
    }
  }

  memory_[0] = 0xffff1000;
  drm_amdgpu_gem_create create{};
  create.in.bo_size = size;
  create.in.domains = AMDGPU_GEM_DOMAIN_GTT;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_AMDGPU_GEM_CREATE, &create), 0);
  const uint32_t handle = create.out.handle;
  drm_amdgpu_gem_mmap mapping{};
  mapping.in.handle = handle;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_AMDGPU_GEM_MMAP, &mapping), 0);
  auto *view = static_cast<uint8_t *>(
      mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, drm_, mapping.out.addr_ptr + 4096));
  ASSERT_NE(view, MAP_FAILED);
  {
    std::ifstream statm("/proc/self/statm");
    ASSERT_TRUE(statm >> pages);
  }
  rlimit limited = original;
  limited.rlim_cur = std::min<rlim_t>(original.rlim_cur, pages * page_size + experiment_headroom);
  ASSERT_EQ(setrlimit(RLIMIT_AS, &limited), 0);
  uint64_t sequence = 0;
  const int result = submit(1, true, &sequence, AMDGPU_HW_IP_COMPUTE, 0, handle);
  const int error = errno;
  ASSERT_EQ(setrlimit(RLIMIT_AS, &original), 0);
  if (token) {
    // shmat needs room for the entire segment before the adapter can retain
    // just the fence page. Failed submission must remain safe to retry.
    ASSERT_EQ(result, -1);
    ASSERT_EQ(error, ENOMEM);
    ASSERT_EQ(submit(1, true, &sequence, AMDGPU_HW_IP_COMPUTE, 0, handle), 0);
  } else {
    ASSERT_EQ(result, 0) << strerror(error);
  }
  ASSERT_EQ(gem_close(drm_, handle), 0);
  drm_syncobj_array signal{};
  signal.handles = reinterpret_cast<uint64_t>(&input_);
  signal.count_handles = 1;
  ASSERT_EQ(ioctl(drm_, DRM_IOCTL_SYNCOBJ_SIGNAL, &signal), 0);
  ASSERT_EQ(wait_output(monotonic_deadline_after(std::chrono::seconds(5))), 0);
  uint64_t observed = 0;
  std::memcpy(&observed, view + 8, sizeof(observed));
  EXPECT_EQ(observed, sequence);
  EXPECT_EQ(munmap(view, 4096), 0);
}

TEST_F(InterposerPm4FileLimitTest, NativeLargeFenceOnlyBufferNeedsOnePage) {
  check_large_fence_mapping(false);
}

TEST_F(InterposerPm4FileLimitTest, TokenLargeFenceOnlyBufferNeedsTemporaryAttachment) {
  check_large_fence_mapping(true);
}

TEST(InterposerGemTest, LowAddressMappingHonorsMap32Bit) {
#ifdef MAP_32BIT
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  const int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  drm_amdgpu_gem_create create{};
  create.in.bo_size = 4 * 1024 * 1024;
  create.in.domains = AMDGPU_GEM_DOMAIN_GTT;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_AMDGPU_GEM_CREATE, &create), 0);
  drm_prime_handle prime{};
  prime.handle = create.out.handle;
  prime.flags = DRM_CLOEXEC | DRM_RDWR;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime), 0);
  void *view = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_32BIT, prime.fd, 0);
  ASSERT_NE(view, MAP_FAILED);
  EXPECT_LT(reinterpret_cast<uintptr_t>(view) + 4095, uintptr_t{1} << 31);
  *static_cast<uint32_t *>(view) = 0x12345678;
  EXPECT_EQ(munmap(view, 4096), 0);
  EXPECT_EQ(close(prime.fd), 0);
  EXPECT_EQ(gem_close(drm, create.out.handle), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
#else
  GTEST_SKIP() << "MAP_32BIT is unavailable on this architecture";
#endif
}

TEST(InterposerDrmTest, PrimaryNodePathHasCharacterDeviceMetadata) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  for (const char *symbol : {"stat", "lstat"}) {
    SCOPED_TRACE(symbol);
    auto function =
        reinterpret_cast<int (*)(const char *, struct stat *)>(dlsym(RTLD_DEFAULT, symbol));
    ASSERT_NE(function, nullptr);
    struct stat node {};
    ASSERT_EQ(function("/dev/dri/card0", &node), 0);
    EXPECT_TRUE(S_ISCHR(node.st_mode));
    EXPECT_EQ(node.st_rdev, makedev(226, 0));
    EXPECT_EQ(function("/dev/dri/card999999", &node), -1);
    EXPECT_EQ(errno, ENOENT);
  }
  for (const char *symbol : {"stat64", "lstat64"}) {
    SCOPED_TRACE(symbol);
    auto function =
        reinterpret_cast<int (*)(const char *, struct stat64 *)>(dlsym(RTLD_DEFAULT, symbol));
    ASSERT_NE(function, nullptr);
    struct stat64 node {};
    ASSERT_EQ(function("/dev/dri/card0", &node), 0);
    EXPECT_TRUE(S_ISCHR(node.st_mode));
    EXPECT_EQ(node.st_rdev, makedev(226, 0));
  }
  close(kfd);
}

TEST(InterposerDrmTest, CanonicalSysfsPathsRetainSimulatedDevice) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  const char *path = "/sys/dev/char/226:0/device/uevent";
  const auto read_contents = [](const char *name) {
    std::ifstream file(name);
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
  };
  const auto expected = read_contents(path);
  ASSERT_FALSE(expected.empty());
  char *allocated = realpath(path, nullptr);
  ASSERT_NE(allocated, nullptr);
  EXPECT_EQ(read_contents(allocated), expected);
  free(allocated);

  char resolved[PATH_MAX];
  ASSERT_EQ(realpath(path, resolved), resolved);
  EXPECT_EQ(read_contents(resolved), expected);
  auto checked = reinterpret_cast<char *(*)(const char *, char *, size_t)>(
      dlsym(RTLD_DEFAULT, "__realpath_chk"));
  ASSERT_NE(checked, nullptr);
  ASSERT_EQ(checked(path, resolved, sizeof(resolved)), resolved);
  EXPECT_EQ(read_contents(resolved), expected);
  ASSERT_EQ(checked("/", resolved, sizeof(resolved)), resolved);
  EXPECT_STREQ(resolved, "/");
  EXPECT_EQ(realpath("/sys/dev/char/226:999999/device/uevent", resolved), nullptr);
  EXPECT_EQ(errno, ENOENT);
  close(kfd);
}

TEST(InterposerDrmTest, MissingMemfdRoutesRenderNodeIoctls) {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  rocjitsu::test::set_syscall_error(SYS_memfd_create, ENOSYS);
  const int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  drm_amdgpu_info_device device{};
  EXPECT_TRUE(query_drm_device_info(drm, &device));
  EXPECT_GT(device.cu_active_number, 0u);
  close(drm);
  close(kfd);
}

// The four-GPU manifest selects renderD128 through renderD131.
// Refuse the next minor in the parent even on a DRM-less host.
TEST(InterposerDrmTest, ManifestDoesNotDelegateUnselectedRenderNode) {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  const int selected = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
  ASSERT_GE(selected, 0);
  errno = 0;
  const int unselected = open("/dev/dri/renderD132", O_RDWR | O_CLOEXEC);
  const int error = errno;
  EXPECT_EQ(unselected, -1);
  EXPECT_EQ(error, ENODEV);
  if (unselected >= 0) {
    close(unselected);
  }
  EXPECT_EQ(close(selected), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, RenderNodePathMetadataMatchesDescriptor) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  struct stat descriptor {};
  ASSERT_EQ(fstat(drm, &descriptor), 0);
  ASSERT_TRUE(S_ISCHR(descriptor.st_mode));

  const std::string path = "/dev/dri/renderD" + std::to_string(configured_drm_render_minor());
  for (const char *symbol : {"stat", "lstat"}) {
    SCOPED_TRACE(symbol);
    auto function =
        reinterpret_cast<int (*)(const char *, struct stat *)>(dlsym(RTLD_DEFAULT, symbol));
    ASSERT_NE(function, nullptr);
    struct stat node {};
    ASSERT_EQ(function(path.c_str(), &node), 0);
    EXPECT_TRUE(S_ISCHR(node.st_mode));
    EXPECT_EQ(node.st_rdev, descriptor.st_rdev);
    ASSERT_EQ(function("/dev/null", &node), 0);
    EXPECT_EQ(node.st_rdev, makedev(1, 3));
    ASSERT_EQ(function("/dev/dri", &node), 0);
    EXPECT_TRUE(S_ISDIR(node.st_mode));
    EXPECT_EQ(function("/dev/dri/renderD999999", &node), -1);
    EXPECT_EQ(errno, ENOENT);
  }
  for (const char *symbol : {"stat64", "lstat64"}) {
    SCOPED_TRACE(symbol);
    auto function =
        reinterpret_cast<int (*)(const char *, struct stat64 *)>(dlsym(RTLD_DEFAULT, symbol));
    ASSERT_NE(function, nullptr);
    struct stat64 node {};
    ASSERT_EQ(function(path.c_str(), &node), 0);
    EXPECT_TRUE(S_ISCHR(node.st_mode));
    EXPECT_EQ(node.st_rdev, descriptor.st_rdev);
  }
  for (const char *symbol : {"__xstat", "__lxstat"}) {
    SCOPED_TRACE(symbol);
    auto function =
        reinterpret_cast<int (*)(int, const char *, struct stat *)>(dlsym(RTLD_DEFAULT, symbol));
    ASSERT_NE(function, nullptr);
    struct stat node {};
    ASSERT_EQ(function(1, path.c_str(), &node), 0);
    EXPECT_TRUE(S_ISCHR(node.st_mode));
    EXPECT_EQ(node.st_rdev, descriptor.st_rdev);
  }
  for (const char *symbol : {"__xstat64", "__lxstat64"}) {
    SCOPED_TRACE(symbol);
    auto function =
        reinterpret_cast<int (*)(int, const char *, struct stat64 *)>(dlsym(RTLD_DEFAULT, symbol));
    ASSERT_NE(function, nullptr);
    struct stat64 node {};
    ASSERT_EQ(function(1, path.c_str(), &node), 0);
    EXPECT_TRUE(S_ISCHR(node.st_mode));
    EXPECT_EQ(node.st_rdev, descriptor.st_rdev);
  }
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerDrmTest, BorrowedDisplayDescriptorUsesSimulatedIdentity) {
  auto report_host =
      reinterpret_cast<void (*)(int, dev_t)>(dlsym(RTLD_DEFAULT, "rj_test_host_drm"));
  ASSERT_NE(report_host, nullptr) << "host DRM identity preload is required";
  int imported = make_sized_memfd(4096);
  ASSERT_GE(imported, 0);
  // A failed cold config read must neither authorize a host ioctl nor
  // allow open to reach a real render node. Retry on the calling thread.
  std::jthread([&] {
    report_host(imported, makedev(226, 128));
    rocjitsu::test::set_syscall_error(SYS_openat, EBUSY);
    drm_version version{};
    EXPECT_EQ(ioctl(imported, DRM_IOCTL_VERSION, &version), -1);
    EXPECT_EQ(errno, ENODEV);
    EXPECT_EQ(open("/dev/dri/renderD128", O_RDWR), -1);
    EXPECT_EQ(errno, ENODEV);
  }).join();
  // Discover through the borrowed descriptor before any GPU open or enumeration.
  // This descriptor bypasses open() just like one received from X11. Neither
  // host minor is required to exist in the configured simulated topology.
  dev_t presentation_device = 0;
  for (dev_t host : {makedev(226, 128), makedev(226, 197)}) {
    SCOPED_TRACE(minor(host));
    report_host(imported, host);
    struct stat info {};
    ASSERT_EQ(fstat(imported, &info), 0);
    ASSERT_TRUE(S_ISCHR(info.st_mode));
    if (presentation_device == 0) {
      presentation_device = info.st_rdev;
    }
    EXPECT_EQ(info.st_rdev, presentation_device);
    const std::string sys = "/sys/dev/char/226:" + std::to_string(minor(info.st_rdev));
    struct stat node {};
    EXPECT_EQ(stat((sys + "/device/drm").c_str(), &node), 0);
    DIR *dir = opendir("/dev/dri");
    ASSERT_NE(dir, nullptr);
    bool matched = false;
    while (const dirent *entry = readdir(dir)) {
      const std::string path = std::string("/dev/dri/") + entry->d_name;
      if (stat(path.c_str(), &node) == 0 && S_ISCHR(node.st_mode) && node.st_rdev == info.st_rdev) {
        matched = true;
      }
    }
    EXPECT_EQ(closedir(dir), 0);
    EXPECT_TRUE(matched) << "libdrm must find the fd in the enumerated DRM nodes";

    struct stat64 large {};
    ASSERT_EQ(fstat64(imported, &large), 0);
    EXPECT_EQ(large.st_rdev, info.st_rdev);
    auto fxstat =
        reinterpret_cast<int (*)(int, int, struct stat *)>(dlsym(RTLD_DEFAULT, "__fxstat"));
    auto fxstat64 =
        reinterpret_cast<int (*)(int, int, struct stat64 *)>(dlsym(RTLD_DEFAULT, "__fxstat64"));
    ASSERT_NE(fxstat, nullptr);
    ASSERT_NE(fxstat64, nullptr);
    ASSERT_EQ(fxstat(1, imported, &node), 0);
    EXPECT_EQ(node.st_rdev, info.st_rdev);
    ASSERT_EQ(fxstat64(1, imported, &large), 0);
    EXPECT_EQ(large.st_rdev, info.st_rdev);

    // An aliased display descriptor is metadata-only, not a physical execution
    // endpoint. Passing this ioctl through would produce ENOTTY on our memfd.
    std::jthread([&] {
      report_host(imported, host);
      rocjitsu::test::set_syscall_error(SYS_openat, EMFILE);
      drm_version version{};
      EXPECT_EQ(ioctl(imported, DRM_IOCTL_VERSION, &version), -1);
      EXPECT_EQ(errno, ENODEV);
    }).join();
  }
  // Primary DRM nodes and unrelated character devices keep their host identity.
  for (dev_t host : {makedev(226, 0), makedev(1, 3)}) {
    report_host(imported, host);
    struct stat info {};
    ASSERT_EQ(fstat(imported, &info), 0);
    EXPECT_EQ(info.st_rdev, host);
    drm_version version{};
    EXPECT_EQ(ioctl(imported, DRM_IOCTL_VERSION, &version), -1);
    EXPECT_EQ(errno, ENOTTY);
  }
  report_host(-1, 0);
  struct stat info {};
  ASSERT_EQ(fstat(imported, &info), 0);
  EXPECT_TRUE(S_ISREG(info.st_mode));
  EXPECT_EQ(close(imported), 0);
}

TEST(InterposerSyncobjTest, VmTimelineWaitObservesSynchronousMapAndUnmap) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int drm = open_drm_render();
  if (drm < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }

  drm_syncobj_create create{};
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_CREATE, &create), 0);
  ASSERT_NE(create.handle, 0u);

  constexpr size_t kBoSize = 0x1000;
  constexpr uint64_t kVa = 0x1000000000ULL;
  int dmabuf = make_sized_memfd(kBoSize);
  ASSERT_GE(dmabuf, 0);
  uint32_t gem_handle = 0;
  ASSERT_TRUE(prime_import(drm, dmabuf, &gem_handle));

  uint32_t handles[] = {create.handle};
  uint64_t points[] = {1};
  drm_syncobj_timeline_wait wait{};
  wait.handles = reinterpret_cast<uintptr_t>(handles);
  wait.points = reinterpret_cast<uintptr_t>(points);
  wait.count_handles = 1;
  wait.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), -1);
  EXPECT_EQ(errno, EINVAL);
  wait.flags |= DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), -1);
  EXPECT_EQ(errno, ETIME);

  const unsigned long gem_va = DRM_AMDGPU_GEM_VA_request();
  drm_amdgpu_gem_va map{};
  map.handle = gem_handle;
  map.operation = AMDGPU_VA_OP_MAP;
  map.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  map.va_address = kVa;
  map.map_size = kBoSize;
  map.vm_timeline_point = 1;
  map.vm_timeline_syncobj_out = create.handle;
  uint32_t input_handle = create.handle;
  map.num_syncobj_handles = 1;
  map.input_fence_syncobj_handles = reinterpret_cast<uintptr_t>(&input_handle);
  EXPECT_EQ(ioctl(drm, gem_va, &map), -1);
  EXPECT_EQ(errno, EINVAL);
  map.num_syncobj_handles = 0;
  // The count is authoritative. A reusable caller buffer may leave this unused
  // pointer non-null when there are no input fences.
  ASSERT_EQ(ioctl(drm, gem_va, &map), 0);

  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), 0);

  drm_amdgpu_gem_va unmap{};
  unmap.handle = gem_handle;
  unmap.operation = AMDGPU_VA_OP_UNMAP;
  unmap.va_address = kVa;
  unmap.map_size = kBoSize;
  unmap.vm_timeline_point = 2;
  unmap.vm_timeline_syncobj_out = create.handle;
  ASSERT_EQ(ioctl(drm, gem_va, &unmap), 0);
  points[0] = unmap.vm_timeline_point;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), 0);

  drm_syncobj_destroy destroy{};
  destroy.handle = create.handle;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), -1);
  EXPECT_EQ(errno, ENOENT);

  EXPECT_EQ(gem_close(drm, gem_handle), 0);
  EXPECT_EQ(close(dmabuf), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerSyncobjTest, VmDelayUpdateSuppressesTimelinePublication) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int drm = open_drm_render();
  if (drm < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }

  drm_syncobj_create create{};
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_CREATE, &create), 0);
  constexpr size_t kBoSize = 0x1000;
  constexpr uint64_t kVa = 0x1000000000ULL;
  int dmabuf = make_sized_memfd(kBoSize);
  ASSERT_GE(dmabuf, 0);
  uint32_t gem_handle = 0;
  ASSERT_TRUE(prime_import(drm, dmabuf, &gem_handle));

  drm_amdgpu_gem_va update{};
  update.handle = gem_handle;
  update.operation = AMDGPU_VA_OP_MAP;
  update.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE | AMDGPU_VM_DELAY_UPDATE;
  update.va_address = kVa;
  update.map_size = kBoSize;
  update.vm_timeline_point = 1;
  update.vm_timeline_syncobj_out = create.handle;
  ASSERT_EQ(ioctl(drm, DRM_AMDGPU_GEM_VA_request(), &update), 0);

  uint32_t handles[] = {create.handle};
  uint64_t points[] = {1};
  drm_syncobj_timeline_wait wait{};
  wait.handles = reinterpret_cast<uintptr_t>(handles);
  wait.points = reinterpret_cast<uintptr_t>(points);
  wait.count_handles = 1;
  wait.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), -1);
  EXPECT_EQ(errno, ETIME);

  update.operation = AMDGPU_VA_OP_UNMAP;
  update.flags = 0;
  ASSERT_EQ(ioctl(drm, DRM_AMDGPU_GEM_VA_request(), &update), 0);
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), 0);

  drm_syncobj_destroy destroy{};
  destroy.handle = create.handle;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);
  EXPECT_EQ(gem_close(drm, gem_handle), 0);
  EXPECT_EQ(close(dmabuf), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerSyncobjTest, GemVaSignalsBinarySyncobjsAtPointZero) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int drm = open_drm_render();
  if (drm < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }

  std::array<drm_syncobj_create, 3> syncobjs{};
  for (auto &syncobj : syncobjs) {
    ASSERT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_CREATE, &syncobj), 0);
  }

  constexpr size_t kBoSize = 0x1000;
  constexpr uint64_t kVa = 0x1000000000ULL;
  int dmabuf = make_sized_memfd(kBoSize);
  ASSERT_GE(dmabuf, 0);
  uint32_t gem_handle = 0;
  ASSERT_TRUE(prime_import(drm, dmabuf, &gem_handle));

  const unsigned long gem_va = DRM_AMDGPU_GEM_VA_request();
  drm_amdgpu_gem_va update{};
  update.handle = gem_handle;
  update.operation = AMDGPU_VA_OP_MAP;
  update.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  update.va_address = kVa;
  update.map_size = kBoSize;
  update.vm_timeline_syncobj_out = syncobjs[0].handle;
  update.vm_timeline_point = 0;
  ASSERT_EQ(ioctl(drm, gem_va, &update), 0);

  auto expect_binary_signaled = [&](uint32_t handle) {
    uint32_t handles[] = {handle};
    uint64_t points[] = {0};
    drm_syncobj_timeline_wait wait{};
    wait.handles = reinterpret_cast<uintptr_t>(handles);
    wait.points = reinterpret_cast<uintptr_t>(points);
    wait.count_handles = 1;
    wait.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
    EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), 0);
  };
  expect_binary_signaled(syncobjs[0].handle);

  update.operation = AMDGPU_VA_OP_UNMAP;
  update.flags = 0;
  update.vm_timeline_syncobj_out = syncobjs[1].handle;
  ASSERT_EQ(ioctl(drm, gem_va, &update), 0);
  expect_binary_signaled(syncobjs[1].handle);

  // A zero output handle still means no fence. Point zero alone must not change
  // that contract, and the mapping remains available for the following CLEAR.
  update.operation = AMDGPU_VA_OP_MAP;
  update.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  update.vm_timeline_syncobj_out = 0;
  ASSERT_EQ(ioctl(drm, gem_va, &update), 0);

  update.handle = 0;
  update.operation = AMDGPU_VA_OP_CLEAR;
  update.flags = 0;
  update.vm_timeline_syncobj_out = syncobjs[2].handle;
  ASSERT_EQ(ioctl(drm, gem_va, &update), 0);
  expect_binary_signaled(syncobjs[2].handle);

  for (const auto &syncobj : syncobjs) {
    drm_syncobj_destroy destroy{};
    destroy.handle = syncobj.handle;
    EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);
  }
  EXPECT_EQ(gem_close(drm, gem_handle), 0);
  EXPECT_EQ(close(dmabuf), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerSyncobjTest, PointZeroOutputReplacesTimelinePayload) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int drm = open_drm_render();
  if (drm < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }

  drm_syncobj_create create{};
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_CREATE, &create), 0);
  constexpr size_t kBoSize = 0x1000;
  constexpr uint64_t kVa = 0x1000000000ULL;
  int dmabuf = make_sized_memfd(kBoSize);
  ASSERT_GE(dmabuf, 0);
  uint32_t gem_handle = 0;
  ASSERT_TRUE(prime_import(drm, dmabuf, &gem_handle));

  drm_amdgpu_gem_va update{};
  update.handle = gem_handle;
  update.operation = AMDGPU_VA_OP_MAP;
  update.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  update.va_address = kVa;
  update.map_size = kBoSize;
  update.vm_timeline_syncobj_out = create.handle;
  update.vm_timeline_point = 2;
  ASSERT_EQ(ioctl(drm, DRM_AMDGPU_GEM_VA_request(), &update), 0);

  uint32_t handles[] = {create.handle};
  uint64_t points[] = {2};
  drm_syncobj_timeline_wait wait{};
  wait.handles = reinterpret_cast<uintptr_t>(handles);
  wait.points = reinterpret_cast<uintptr_t>(points);
  wait.count_handles = 1;
  wait.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), 0);

  update.operation = AMDGPU_VA_OP_UNMAP;
  update.flags = 0;
  update.vm_timeline_point = 0;
  ASSERT_EQ(ioctl(drm, DRM_AMDGPU_GEM_VA_request(), &update), 0);

  points[0] = 0;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), 0);
  points[0] = 2;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), -1);
  EXPECT_EQ(errno, EINVAL);

  drm_syncobj_destroy destroy{};
  destroy.handle = create.handle;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);
  EXPECT_EQ(gem_close(drm, gem_handle), 0);
  EXPECT_EQ(close(dmabuf), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerSyncobjTest, DuplicateDrmFdsShareNamespaceAndLifetime) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int drm = open_drm_render();
  if (drm < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }
  int drm_dup = dup(drm);
  ASSERT_GE(drm_dup, 0);

  drm_syncobj_create create{};
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_CREATE, &create), 0);
  ASSERT_NE(create.handle, 0u);
  EXPECT_EQ(close(drm), 0);

  uint32_t handles[] = {create.handle};
  uint64_t points[] = {1};
  drm_syncobj_timeline_wait wait{};
  wait.handles = reinterpret_cast<uintptr_t>(handles);
  wait.points = reinterpret_cast<uintptr_t>(points);
  wait.count_handles = 1;
  wait.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
  EXPECT_EQ(ioctl(drm_dup, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), -1);
  EXPECT_EQ(errno, EINVAL);

  drm_syncobj_destroy destroy{};
  destroy.handle = create.handle;
  EXPECT_EQ(ioctl(drm_dup, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);
  EXPECT_EQ(close(drm_dup), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerSyncobjTest, IndependentDrmOpensHaveSeparateNamespaces) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int first_drm = open_drm_render();
  int second_drm = open_drm_render();
  if (first_drm < 0 || second_drm < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }

  drm_syncobj_create create{};
  ASSERT_EQ(ioctl(first_drm, DRM_IOCTL_SYNCOBJ_CREATE, &create), 0);
  drm_syncobj_destroy destroy{};
  destroy.handle = create.handle;
  EXPECT_EQ(ioctl(second_drm, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), -1);
  EXPECT_EQ(errno, EINVAL);
  EXPECT_EQ(ioctl(first_drm, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);

  EXPECT_EQ(close(second_drm), 0);
  EXPECT_EQ(close(first_drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerSyncobjTest, CreateSignaledSeedsOnlyTheInitialPoint) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int drm = open_drm_render();
  if (drm < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }

  drm_syncobj_create create{};
  create.flags = DRM_SYNCOBJ_CREATE_SIGNALED;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_CREATE, &create), 0);
  uint32_t handles[] = {create.handle};
  uint64_t points[] = {0};
  drm_syncobj_timeline_wait wait{};
  wait.handles = reinterpret_cast<uintptr_t>(handles);
  wait.points = reinterpret_cast<uintptr_t>(points);
  wait.count_handles = 1;
  wait.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
  wait.first_signaled = 17;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), 0);
  EXPECT_EQ(wait.first_signaled, UINT32_MAX);

  points[0] = 1;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), -1);
  EXPECT_EQ(errno, EINVAL);
  wait.flags |= DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), -1);
  EXPECT_EQ(errno, ETIME);
  wait.flags = 1u << 31;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), -1);
  EXPECT_EQ(errno, EINVAL);

  drm_syncobj_create second{};
  second.flags = DRM_SYNCOBJ_CREATE_SIGNALED;
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_CREATE, &second), 0);
  uint32_t any_handles[] = {create.handle, second.handle};
  uint64_t any_points[] = {1, 0};
  wait.handles = reinterpret_cast<uintptr_t>(any_handles);
  wait.points = reinterpret_cast<uintptr_t>(any_points);
  wait.count_handles = 2;
  wait.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;
  wait.first_signaled = UINT32_MAX;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), 0);
  EXPECT_EQ(wait.first_signaled, 1u);

  drm_syncobj_destroy destroy{};
  destroy.handle = create.handle;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);
  destroy.handle = second.handle;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerSyncobjTest, WaitValidationMatchesDrm) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int drm = open_drm_render();
  if (drm < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }

  drm_syncobj_timeline_wait empty{};
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &empty), 0);
  empty.pad = UINT32_MAX;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &empty), 0);
  empty.pad = 0;
  empty.flags = 1u << 31;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &empty), -1);
  EXPECT_EQ(errno, EINVAL);

  drm_syncobj_wait binary{};
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_WAIT, &binary), 0);
  binary.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT |
                 DRM_SYNCOBJ_WAIT_FLAGS_WAIT_DEADLINE;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_WAIT, &binary), 0);
  for (uint32_t flags : std::array<uint32_t, 2>{DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE, 1u << 31}) {
    binary.flags = flags;
    EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_WAIT, &binary), -1);
    EXPECT_EQ(errno, EINVAL);
  }

  drm_syncobj_create create{};
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_CREATE, &create), 0);
  uint32_t handles[] = {create.handle};
  uint64_t points[] = {1};
  drm_syncobj_timeline_wait wait{};
  wait.handles = reinterpret_cast<uintptr_t>(handles);
  wait.points = reinterpret_cast<uintptr_t>(points);
  wait.count_handles = 1;
  wait.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), -1);
  EXPECT_EQ(errno, ETIME);

  uint32_t mixed_handles[] = {create.handle, UINT32_MAX};
  uint64_t mixed_points[] = {1, 0};
  wait.handles = reinterpret_cast<uintptr_t>(mixed_handles);
  wait.points = reinterpret_cast<uintptr_t>(mixed_points);
  wait.count_handles = 2;
  wait.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;
  wait.first_signaled = 17;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), -1);
  EXPECT_EQ(errno, ENOENT);
  EXPECT_EQ(wait.first_signaled, 17u);

  wait.count_handles = 1;
  wait.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
  wait.handles = 1;
  wait.points = reinterpret_cast<uintptr_t>(points);
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), -1);
  EXPECT_EQ(errno, EFAULT);

  wait.handles = reinterpret_cast<uintptr_t>(handles);
  wait.points = 1;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), -1);
  EXPECT_EQ(errno, EFAULT);

  drm_syncobj_destroy destroy{};
  destroy.handle = create.handle;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerSyncobjTest, OversizedBinaryWaitAllocationIsFatal) {
  // These runtimes reserve large shadow mappings that conflict with RLIMIT_AS.
  if (dlsym(RTLD_DEFAULT, "__asan_init") || dlsym(RTLD_DEFAULT, "__tsan_init")) {
    GTEST_SKIP() << "address-space limits are incompatible with ASan and TSan";
  }

  constexpr char kChildEnv[] = "RJ_TEST_SYNCOBJ_MEMORY_LIMIT";
  if (!getenv(kChildEnv)) {
    // Re-exec before limiting memory so the interposer owns a fresh backend.
    std::string child_env = std::string(kChildEnv) + "=1";
    std::vector<char *> environment;
    for (char **entry = environ; *entry; ++entry) {
      environment.push_back(*entry);
    }
    environment.push_back(child_env.data());
    environment.push_back(nullptr);
    char executable[] = "/proc/self/exe";
    char filter[] = "--gtest_filter=InterposerSyncobjTest.OversizedBinaryWaitAllocationIsFatal";
    char uncaught[] = "--gtest_catch_exceptions=0";
    char *arguments[] = {executable, filter, uncaught, nullptr};
    pid_t child = -1;
    ASSERT_EQ(posix_spawn(&child, executable, nullptr, nullptr, arguments, environment.data()), 0);
    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFSIGNALED(status));
    EXPECT_EQ(WTERMSIG(status), SIGABRT);
    return;
  }

  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int drm = open_drm_render();
  ASSERT_GE(drm, 0);

  struct rlimit original {};
  ASSERT_EQ(getrlimit(RLIMIT_AS, &original), 0);
  size_t virtual_pages = 0;
  {
    std::ifstream statm("/proc/self/statm");
    ASSERT_TRUE(statm >> virtual_pages);
  }
  const long page_size = sysconf(_SC_PAGESIZE);
  ASSERT_GT(page_size, 0);
  // Leave room for background driver threads while rejecting the oversized
  // wait allocation, regardless of the backend's existing VM reservations.
  struct rlimit limited = original;
  limited.rlim_cur =
      std::min<rlim_t>(original.rlim_cur, virtual_pages * page_size + rlim_t{512} * 1024 * 1024);
  drm_syncobj_wait wait{};
  wait.handles = 1;
  wait.count_handles = UINT32_MAX;
  ASSERT_EQ(setrlimit(RLIMIT_AS, &limited), 0);
  const int result = ioctl(drm, DRM_IOCTL_SYNCOBJ_WAIT, &wait);
  const int wait_errno = errno;
  ASSERT_EQ(setrlimit(RLIMIT_AS, &original), 0);
  FAIL() << "expected fatal allocation failure, but wait returned " << result << " with errno "
         << wait_errno;
}

TEST(InterposerSyncobjTest, DestroyRejectsInvalidInput) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int drm = open_drm_render();
  if (drm < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }

  drm_syncobj_destroy destroy{};
  destroy.handle = UINT32_MAX;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), -1);
  EXPECT_EQ(errno, EINVAL);

  drm_syncobj_create create{};
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_CREATE, &create), 0);
  destroy.handle = create.handle;
  destroy.pad = 1;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), -1);
  EXPECT_EQ(errno, EINVAL);
  destroy.pad = 0;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);

  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerSyncobjTest, TimelineWaitBlocksUntilSignalOrDeadline) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int drm = open_drm_render();
  if (drm < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }

  drm_syncobj_create create{};
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_CREATE, &create), 0);
  constexpr size_t kBoSize = 0x1000;
  constexpr uint64_t kVa = 0x1000000000ULL;
  int dmabuf = make_sized_memfd(kBoSize);
  ASSERT_GE(dmabuf, 0);
  uint32_t gem_handle = 0;
  ASSERT_TRUE(prime_import(drm, dmabuf, &gem_handle));

  uint32_t handles[] = {create.handle};
  uint64_t points[] = {1};
  drm_syncobj_timeline_wait wait{};
  wait.handles = reinterpret_cast<uintptr_t>(handles);
  wait.points = reinterpret_cast<uintptr_t>(points);
  wait.count_handles = 1;
  wait.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;
  wait.timeout_nsec = monotonic_deadline_after(std::chrono::seconds(1));

  std::barrier ready(2);
  std::atomic<int> wait_rc{-2};
  std::atomic<int> wait_errno{0};
  std::thread waiter([&] {
    ready.arrive_and_wait();
    wait_rc = ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait);
    wait_errno = errno;
  });
  ready.arrive_and_wait();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  const unsigned long gem_va = DRM_AMDGPU_GEM_VA_request();
  drm_amdgpu_gem_va map{};
  map.handle = gem_handle;
  map.operation = AMDGPU_VA_OP_MAP;
  map.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  map.va_address = kVa;
  map.map_size = kBoSize;
  map.vm_timeline_point = 1;
  map.vm_timeline_syncobj_out = create.handle;
  const int map_rc = ioctl(drm, gem_va, &map);
  waiter.join();
  ASSERT_EQ(map_rc, 0);
  EXPECT_EQ(wait_rc.load(), 0) << "wait errno=" << wait_errno.load();

  points[0] = 2;
  wait.timeout_nsec = monotonic_deadline_after(std::chrono::milliseconds(100));
  const auto timeout_start = std::chrono::steady_clock::now();
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), -1);
  const auto timeout_elapsed = std::chrono::steady_clock::now() - timeout_start;
  EXPECT_EQ(errno, ETIME);
  EXPECT_GE(timeout_elapsed, std::chrono::milliseconds(50));

  drm_amdgpu_gem_va unmap{};
  unmap.handle = gem_handle;
  unmap.operation = AMDGPU_VA_OP_UNMAP;
  unmap.va_address = kVa;
  unmap.map_size = kBoSize;
  EXPECT_EQ(ioctl(drm, gem_va, &unmap), 0);
  drm_syncobj_destroy destroy{};
  destroy.handle = create.handle;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);
  EXPECT_EQ(gem_close(drm, gem_handle), 0);
  EXPECT_EQ(close(dmabuf), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerSyncobjTest, TimelineWaitReturnsEintrForSignal) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int drm = open_drm_render();
  if (drm < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }

  drm_syncobj_create create{};
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_CREATE, &create), 0);
  uint32_t handles[] = {create.handle};
  uint64_t points[] = {1};
  drm_syncobj_timeline_wait wait{};
  wait.handles = reinterpret_cast<uintptr_t>(handles);
  wait.points = reinterpret_cast<uintptr_t>(points);
  wait.count_handles = 1;
  wait.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;
  wait.timeout_nsec = monotonic_deadline_after(std::chrono::seconds(2));

  struct sigaction action {};
  struct sigaction old_action {};
  action.sa_handler = noop_signal_handler;
  sigemptyset(&action.sa_mask);
  action.sa_flags = 0;
  ASSERT_EQ(sigaction(SIGUSR1, &action, &old_action), 0);

  std::atomic<bool> entered{false};
  std::atomic<int> wait_rc{-2};
  std::atomic<int> wait_errno{0};
  const auto start = std::chrono::steady_clock::now();
  std::thread waiter([&] {
    entered.store(true, std::memory_order_release);
    wait_rc = ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait);
    wait_errno = errno;
  });
  while (!entered.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  const auto signal_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
  while (wait_rc.load(std::memory_order_acquire) == -2 &&
         std::chrono::steady_clock::now() < signal_deadline) {
    EXPECT_EQ(pthread_kill(waiter.native_handle(), SIGUSR1), 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  waiter.join();
  const auto elapsed = std::chrono::steady_clock::now() - start;
  EXPECT_EQ(wait_rc.load(), -1);
  EXPECT_EQ(wait_errno.load(), EINTR);
  EXPECT_LT(elapsed, std::chrono::seconds(1));
  EXPECT_EQ(sigaction(SIGUSR1, &old_action, nullptr), 0);

  drm_syncobj_destroy destroy{};
  destroy.handle = create.handle;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerSyncobjTest, TimelineWaitAllowsThreadExitFromSignal) {
  auto ref_count =
      reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "rj_interposer_test_local_ref_count"));
  ASSERT_NE(ref_count, nullptr);
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  const int refs_before_drm = ref_count();
  int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  drm_syncobj_create create{};
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_CREATE, &create), 0);
  uint64_t point = 1;
  drm_syncobj_timeline_wait wait{};
  wait.handles = reinterpret_cast<uintptr_t>(&create.handle);
  wait.points = reinterpret_cast<uintptr_t>(&point);
  wait.count_handles = 1;
  wait.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;
  wait.timeout_nsec = monotonic_deadline_after(std::chrono::seconds(5));

  // Model Wine terminating a thread while a C driver is blocked in ioctl. Avoid
  // inheriting the C++ libc header's noexcept declaration in the caller, too.
  auto call = reinterpret_cast<int (*)(int, unsigned long, ...)>(dlsym(RTLD_DEFAULT, "ioctl"));
  ASSERT_NE(call, nullptr);
  // TSan delivers SIGSYS immediately. It can defer SIGUSR1 until the waiter
  // tries to reacquire the mutex, which would unwind from inside the lock call.
  constexpr int kExitSignal = SIGSYS;
  struct sigaction action {
  }, old_action{};
  action.sa_handler = +[](int) { pthread_exit(nullptr); };
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(kExitSignal, &action, &old_action), 0);
  std::atomic<pid_t> tid{0};
  bool cleaned_up = false, returned = false;
  std::thread waiter([&] {
    // Observe native cleanup even when C++ exception unwinding is disabled.
    pthread_cleanup_push(
        +[](void *argument) { *static_cast<bool *>(argument) = true; }, &cleaned_up);
    tid.store(syscall(SYS_gettid), std::memory_order_release);
    (void)call(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait);
    returned = true;
    pthread_cleanup_pop(0);
  });
  // Wait for the actual futex sleep so a signal during setup cannot make this
  // pass without exercising native thread exit through the interposer.
  bool blocked = false;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < deadline) {
    if (pid_t id = tid.load(std::memory_order_acquire)) {
      std::ifstream state("/proc/self/task/" + std::to_string(id) + "/syscall");
      long number;
      unsigned long address, operation;
      if (state >> number >> std::hex >> address >> operation && number == SYS_futex &&
          operation == FUTEX_WAIT_BITSET_PRIVATE) {
        blocked = true;
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  if (blocked) {
    EXPECT_EQ(pthread_kill(waiter.native_handle(), kExitSignal), 0);
  }
  waiter.join();
  EXPECT_TRUE(blocked);
  EXPECT_TRUE(cleaned_up);
  EXPECT_FALSE(returned);
  EXPECT_EQ(sigaction(kExitSignal, &old_action, nullptr), 0);
  drm_syncobj_destroy destroy{};
  destroy.handle = create.handle;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);
  // Check before final KFD close so backend teardown cannot hide a leaked lease.
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(ref_count(), refs_before_drm);
  EXPECT_EQ(close(kfd), 0);
}

namespace {

static auto interposer_ownership_hook() {
  return reinterpret_cast<bool (*)()>(dlsym(RTLD_DEFAULT, "rj_interposer_test_owns_context"));
}

static void check_child_ownership(bool (*owns)(), bool expected) {
  const pid_t child = fork();
  if (!child) {
    _exit(owns() == expected ? 0 : 1);
  }
  ASSERT_GT(child, 0);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  EXPECT_EQ(status, 0);
}

void check_fresh_fork_backends(bool concurrent_mappings) {
  std::atomic<bool> drain{false}, finished{false};
  std::jthread mappings;
  const auto owns = interposer_ownership_hook();
  if (concurrent_mappings) {
    ASSERT_NE(owns, nullptr);
    using RemapHook = void (*)(void (*)(bool (*)(), void *), void *);
    const auto arm =
        reinterpret_cast<RemapHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_remap"));
    ASSERT_NE(arm, nullptr);
    std::promise<void> started;
    auto ready = started.get_future();
    mappings = std::jthread([&, arm, gap = std::move(started)](std::stop_token stop) mutable {
      const int zero = open("/dev/zero", O_RDWR | O_CLOEXEC);
      ASSERT_GE(zero, 0);
      // A large-page-aligned source takes both procfs checks in mremap.
      // Clone a shared page onto another owned page without leaving a hole.
      constexpr uintptr_t alignment = 2U << 20;
      const size_t size = static_cast<size_t>(getpagesize());
      auto *range = static_cast<char *>(
          mmap(nullptr, alignment + 2 * size, PROT_READ, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
      ASSERT_NE(range, MAP_FAILED);
      char *src = range + (-reinterpret_cast<uintptr_t>(range) % alignment);
      // Force a rewritten maps snapshot without starting a backend.
      const int marker = memfd_create("rocjitsu_remote_kfd", MFD_CLOEXEC);
      ASSERT_GE(marker, 0);
      ASSERT_EQ(ftruncate(marker, size), 0);
      void *view = mmap(nullptr, size, PROT_READ, MAP_SHARED, marker, 0);
      ASSERT_NE(view, MAP_FAILED);
      EXPECT_EQ(close(marker), 0);
      // No procfs reader is open here. Only the remap's outer
      // pin can keep a child from taking ownership across the gap.
      auto pause = [&](bool (*pending)()) {
        gap.set_value();
        drain.wait(false);
        // Resume during the next fork, or after it if this thread
        // missed the entire grace period.
        while (!pending() && !finished.load()) {
          std::this_thread::yield();
        }
      };
      arm([](bool (*pending)(), void *arg) { (*static_cast<decltype(pause) *>(arg))(pending); },
          &pause);
      ASSERT_EQ(mremap(src, 0, size, MREMAP_MAYMOVE | MREMAP_FIXED, src + size), src + size);
      ASSERT_TRUE(drain.load());
      // The final iteration starts after the concurrent forks. Both
      // marked reads and the following fresh child must then succeed.
      bool last = false;
      while (!last) {
        last = stop.stop_requested();
        const int maps = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
        if (maps >= 0) {
          EXPECT_EQ(close(maps), 0);
        } else {
          EXPECT_FALSE(last);
          EXPECT_EQ(errno, EAGAIN);
        }
        FILE *stream = fopen("/proc/self/maps", "re");
        if (stream) {
          EXPECT_EQ(fclose(stream), 0);
        } else {
          EXPECT_FALSE(last);
          EXPECT_EQ(errno, EAGAIN);
        }
        EXPECT_EQ(mremap(src, 0, size, MREMAP_MAYMOVE | MREMAP_FIXED, src + size), src + size);
        // Exercise both private fd registries before backend creation. The
        // child must not inherit locks held by a vanished parent thread.
        int ends[2];
        ASSERT_EQ(pipe2(ends, O_CLOEXEC), 0);
        EXPECT_EQ(dup2(ends[0], ends[1]), ends[1]);
        EXPECT_EQ(close(ends[0]), 0);
        EXPECT_EQ(close(ends[1]), 0);
        void *page = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE, zero, 0);
        if (page != MAP_FAILED) {
          munmap(page, 4096);
        }
      }
      EXPECT_EQ(munmap(view, size), 0);
      EXPECT_EQ(munmap(range, alignment + 2 * size), 0);
      EXPECT_EQ(close(zero), 0);
    });
    ready.wait();
    check_child_ownership(owns, false);
    drain.store(true);
    drain.notify_one();
  }
  using Clock = std::chrono::steady_clock;
  for (int iteration = 0; iteration < (concurrent_mappings ? 5 : 4); ++iteration) {
    // Let one fork drain the remap. Later pairs check
    // that an admission delayed by one fork is counted by the next.
    pid_t previous = -1;
    if (concurrent_mappings && iteration != 0) {
      previous = fork();
      ASSERT_GE(previous, 0);
      if (previous == 0) {
        _exit(0);
      }
    }
    const auto start = Clock::now();
    const pid_t child = fork();
    if (child != 0 && iteration == 0) {
      finished.store(true);
    }
    if (previous > 0 && child != 0) {
      int status = 0;
      EXPECT_EQ(waitpid(previous, &status, 0), previous);
      EXPECT_EQ(status, 0);
    }
    ASSERT_GE(child, 0);
    if (child == 0) {
      alarm(10);
      // If an operation outlived the deadline, the rejected child
      // must refuse KFD before exec. An accepted child must start.
      if (concurrent_mappings && !owns()) {
        // No admission can have timed out across this single fork if
        // the entire call took less than the grace period.
        if (iteration == 0 && Clock::now() - start < std::chrono::milliseconds(100)) {
          _exit(16);
        }
        const int kfd = open_kfd();
        _exit(kfd < 0 && errno == ENODEV ? 0 : 15);
      }
      const pid_t grandchild = fork();
      if (grandchild < 0) {
        _exit(10);
      }
      if (grandchild > 0) {
        int status = 0;
        if (waitpid(grandchild, &status, 0) != grandchild || !WIFEXITED(status) ||
            WEXITSTATUS(status) != 0) {
          _exit(11);
        }
      } else {
        alarm(8); // Timers do not survive fork. Give the child time to reap us.
      }
      // A single-threaded fork may leave the stream list untouched.
      // A new thread must still be able to acquire it in the child.
      if (!concurrent_mappings) {
        std::thread([] { fflush(nullptr); }).join();
      }
      const int kfd = open_kfd();
      if (kfd < 0 || !kfd_version_ok(kfd)) {
        _exit(12);
      }
      struct stat info {};
      if (syscall(SYS_fstat, kfd, &info) != 0 || S_ISCHR(info.st_mode)) {
        _exit(13); // The child must use a simulator descriptor, never host KFD.
      }
      if (close(kfd) != 0) {
        _exit(14);
      }
      _exit(0);
    }
    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status));
    ASSERT_EQ(WEXITSTATUS(status), 0);
  }
  if (mappings.joinable()) {
    mappings.request_stop();
    mappings.join();
    check_fresh_child_startup();
  }
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  EXPECT_TRUE(kfd_version_ok(kfd));
  EXPECT_EQ(close(kfd), 0);
}

} // namespace

// Run in a fresh executable so the parent has not used a GPU backend. Keep the
// parent single-threaded here so TSan can instrument the new child backend threads.
TEST(InterposerFreshForkTest, ChildAndGrandchildInitializeIndependentBackends) {
  check_fresh_fork_backends(/*concurrent_mappings=*/false);
}

// The polling task appears in procfs even while libc is single-threaded.
TEST(InterposerFreshForkTest, KernelWorkerDoesNotStrandChildStreams) {
#if defined(SYS_io_uring_setup) && defined(IORING_SETUP_SQPOLL)
  io_uring_params params{};
  params.flags = IORING_SETUP_SQPOLL;
  params.sq_thread_idle = 1;
  const int ring = static_cast<int>(syscall(SYS_io_uring_setup, 8, &params));
  if (ring < 0) {
    GTEST_SKIP() << "SQPOLL unavailable: " << strerror(errno);
  }
  check_fresh_fork_backends(/*concurrent_mappings=*/false);
  EXPECT_EQ(close(ring), 0);
#else
  GTEST_SKIP() << "SQPOLL unavailable in the build headers";
#endif
}

static void check_pending_alias_close(bool socket) {
  const auto on_fd = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  ASSERT_NE(on_fd, nullptr);
  const auto owns = interposer_ownership_hook();
  ASSERT_NE(owns, nullptr);
  const int file = make_sized_memfd(4096);
  ASSERT_GE(file, 0);
  int ends[2] = {-1, -1};
  if (socket) {
    ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, ends), 0);
  }
  const int original = socket ? ends[1] : file;
  struct stat before {};
  ASSERT_EQ(syscall(SYS_fstat, original, &before), 0);
  std::barrier gate(2);
  int alias = -1;
  auto pause = [&](int fd) {
    alias = fd;
    gate.arrive_and_wait();
    gate.arrive_and_wait();
  };
  std::jthread closing([&] {
    auto arm_close = [&] {
      on_fd([](int fd, void *arg) { (*static_cast<decltype(pause) *>(arg))(fd); }, &pause);
    };
    if (socket) {
      // The public target now has hooks before and after the native swap.
      auto arm_after = [&] {
        on_fd([](int, void *arg) { (*static_cast<decltype(arm_close) *>(arg))(); }, &arm_close);
      };
      on_fd([](int, void *arg) { (*static_cast<decltype(arm_after) *>(arg))(); }, &arm_after);
      EXPECT_EQ(dup2(file, ends[1]), ends[1]);
      return;
    }
    arm_close();
    void *page = mmap(nullptr, 4096, PROT_READ, MAP_SHARED, file, 0);
    EXPECT_NE(page, MAP_FAILED);
    if (page != MAP_FAILED) {
      EXPECT_EQ(munmap(page, 4096), 0);
    }
  });
  // Only the temporary alias is keeping the displaced socket or mapping pin live.
  gate.arrive_and_wait();
  EXPECT_NE(alias, original);
  EXPECT_NE(alias, file);
  struct stat live {};
  EXPECT_EQ(syscall(SYS_fstat, alias, &live), 0);
  EXPECT_EQ(live.st_dev, before.st_dev);
  EXPECT_EQ(live.st_ino, before.st_ino);
  const pid_t child = fork();
  if (child == 0) {
    if (owns()) {
      _exit(2);
    }
    _exit(open_kfd() < 0 && errno == ENODEV ? 0 : 1);
  }
  gate.arrive_and_wait();
  closing.join();
  EXPECT_EQ(close(file), 0);
  ASSERT_GT(child, 0);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
  if (socket) {
    char byte;
    EXPECT_EQ(recv(ends[0], &byte, 1, MSG_DONTWAIT), 0);
    EXPECT_EQ(close(ends[0]), 0);
    EXPECT_EQ(close(ends[1]), 0);
  }
}

TEST(InterposerFreshForkTest, PendingMappingCloseRequiresExec) {
  check_pending_alias_close(/*socket=*/false);
}

TEST(InterposerFreshForkTest, PendingSocketCloseRequiresExec) {
  check_pending_alias_close(/*socket=*/true);
}

// The observer finishes before the swap. Its placeholder in the vacated
// target remains private until the replacement retires.
TEST(InterposerFreshForkTest, PendingMarkerRequiresExec) {
  const auto owns = interposer_ownership_hook();
  ASSERT_NE(owns, nullptr);
  const auto on_fd = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  ASSERT_NE(on_fd, nullptr);
  const int source = make_sized_memfd(4096);
  ASSERT_GE(source, 0);
  FILE *stream = fopen("/dev/null", "r");
  ASSERT_NE(stream, nullptr);
  const int target = fileno(stream);
  std::barrier gate(2);
  auto install_marker = [&](int fd) {
    ASSERT_EQ(fd, target);
    ASSERT_EQ(fclose(stream), 0);
    const int maps = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
    ASSERT_GE(maps, 0);
    ASSERT_NE(maps, target);
    EXPECT_EQ(close(maps), 0);
    char label[128];
    const auto path = "/proc/self/fd/" + std::to_string(target);
    const auto n = readlink(path.c_str(), label, sizeof(label));
    ASSERT_GT(n, 0);
    ASSERT_NE(std::string_view(label, n).find("rocjitsu-pending-"), std::string_view::npos);
  };
  std::jthread swapping([&] {
    auto pause = [&](int fd) {
      install_marker(fd);
      gate.arrive_and_wait();
      gate.arrive_and_wait();
    };
    on_fd([](int fd, void *arg) { (*static_cast<decltype(pause) *>(arg))(fd); }, &pause);
    EXPECT_EQ(dup2(source, target), target);
    gate.arrive_and_wait();
    // Keep a finished, unjoined thread out of the child's TSan state.
    gate.arrive_and_wait();
  });
  gate.arrive_and_wait();
  check_child_ownership(owns, false);
  // Retire the marker between the next prepare and child hooks. Only
  // the revision can reject this fork once the count returns to zero.
  on_fd(
      [](int, void *arg) {
        auto &sync = *static_cast<std::barrier<> *>(arg);
        sync.arrive_and_wait();
        sync.arrive_and_wait();
      },
      &gate);
  check_child_ownership(owns, false);
  gate.arrive_and_wait();
  swapping.join();
  check_child_ownership(owns, true);
  EXPECT_EQ(close(target), 0);
  EXPECT_EQ(close(source), 0);
}

enum class ObserverWait {
  None,
  Input,
  Remap,
  Recheck,
  Retirement,
  Output,
  Stream,
  Mapping,
  MappingClose,
  FixedClose,
  NoReplaceClose,
  HugeClose
};

// A procfs fd link can name a FIFO. The writer needs fork to return
// while openat holds the private descriptor lock in the reader.
static void block_registry_on_fifo(const char *path) {
  using Block = int (*)(const char *);
  const auto block =
      reinterpret_cast<Block>(dlsym(RTLD_DEFAULT, "rj_interposer_test_block_registry"));
  ASSERT_NE(block, nullptr);
  EXPECT_EQ(block(path), 0);
}

static void check_blocked_observer(ObserverWait where) {
  ProcInputFixture fixture;
  const auto owns = interposer_ownership_hook();
  ASSERT_NE(owns, nullptr);
  rocjitsu::test::ScopedTempDirectory dir;
  ASSERT_TRUE(dir.initialize("rj-observer-"));
  const auto fifo = dir.path() + "/maps";
  ASSERT_EQ(mkfifo(fifo.c_str(), 0600), 0);
  const int directory = open(dir.path().c_str(), O_DIRECTORY | O_RDONLY | O_CLOEXEC);
  ASSERT_GE(directory, 0);
  const auto path = "/proc/self/fd/" + std::to_string(directory) + "/maps";
  constexpr size_t alignment = 2U << 20;
  const size_t page = static_cast<size_t>(getpagesize());
  char *range = nullptr;
  const bool no_replace = where == ObserverWait::NoReplaceClose;
  const bool fixed = where == ObserverWait::FixedClose || no_replace;
  const bool huge = where == ObserverWait::HugeClose;
  const bool mapped = fixed || huge || where == ObserverWait::MappingClose;
  const bool mapping = where == ObserverWait::Mapping || mapped;
  int file = -1;
  if (mapping) {
    file =
        memfd_create("rocjitsu_exit_view", MFD_CLOEXEC | (huge ? MFD_HUGETLB | MFD_HUGE_2MB : 0));
    // Exercise the optional hugetlb case without faulting in physical pages.
    if (huge && file < 0) {
      EXPECT_EQ(close(directory), 0);
      return;
    }
    ASSERT_GE(file, 0);
    ASSERT_EQ(ftruncate(file, static_cast<off_t>(huge ? alignment : page)), 0);
    if (huge) {
      void *probe = mmap(nullptr, page, PROT_READ, MAP_SHARED | MAP_NORESERVE, file, 0);
      if (probe == MAP_FAILED) {
        EXPECT_EQ(close(file), 0);
        EXPECT_EQ(close(directory), 0);
        return;
      }
      ASSERT_EQ(munmap(probe, alignment), 0);
    }
  }
  if (fixed) {
    range = static_cast<char *>(mmap(nullptr, page, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    ASSERT_NE(range, MAP_FAILED);
  }
  const bool remap = where == ObserverWait::Remap || where == ObserverWait::Recheck ||
                     where == ObserverWait::Retirement;
  const bool output = where == ObserverWait::Output || where == ObserverWait::Stream;
  if (remap) {
    range = static_cast<char *>(
        mmap(nullptr, alignment + 2 * page, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    ASSERT_NE(range, MAP_FAILED);
  }
  const auto marked = "/proc/self/fd/" + std::to_string(directory) + "/smaps";
  if (output) {
    std::ofstream file(dir.path() + "/smaps");
    file << "/memfd:rocjitsu_remote_kfd (deleted)\n";
    file.close();
    ASSERT_TRUE(file.good());
  }

  WorkerSyscall blocked;
  std::barrier gate(2);
  std::atomic<bool> resumed{false};
  std::jthread waiting;
  bool returned = false;
  if (where != ObserverWait::None) {
    const auto on_fd = reinterpret_cast<FdHook>(
        dlsym(RTLD_DEFAULT, mapped ? "rj_interposer_test_borrowed" : "rj_interposer_test_next_fd"));
    ASSERT_NE(on_fd, nullptr);
    waiting = std::jthread([&, on_fd] {
      blocked.attach();
      auto pause = [&] {
        gate.arrive_and_wait();
        gate.arrive_and_wait();
        resumed.store(true);
      };
      // Pause before taking the input, while holding it for the remap
      // query, or just before creating a rewritten snapshot.
      // A mapping can wait for the registry before acquiring its
      // descriptor or after the kernel has installed the view.
      if (where == ObserverWait::Recheck) {
        using RemapHook = void (*)(void (*)(bool (*)(), void *), void *);
        auto arm =
            reinterpret_cast<RemapHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_remap"));
        arm([](bool (*)(), void *arg) { (*static_cast<decltype(pause) *>(arg))(); }, &pause);
      } else if (output || where == ObserverWait::Retirement || mapped) {
        on_fd([](int, void *arg) { (*static_cast<decltype(pause) *>(arg))(); }, &pause);
      } else {
        pause();
      }
      if (mapping) {
        if (no_replace) {
          EXPECT_EQ(munmap(range, page), 0);
        }
        const int fixed_flag = no_replace ? MAP_FIXED_NOREPLACE : (fixed ? MAP_FIXED : 0);
        const int flags = huge ? MAP_SHARED | MAP_NORESERVE : MAP_PRIVATE | fixed_flag;
        (void)mmap(range, page, PROT_READ, flags, file, 0);
      } else if (remap) {
        char *src = range + (-reinterpret_cast<uintptr_t>(range) % alignment);
        (void)mremap(src, 2 * page, page, 0);
      } else if (where == ObserverWait::Stream) {
        if (auto *stream = fopen(marked.c_str(), "re")) {
          fclose(stream);
        }
      } else {
        const int fd = open(output ? marked.c_str() : "/proc/self/maps", O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
          close(fd);
        }
      }
      returned = true;
    });
    gate.arrive_and_wait();
    // At this point the marked input is closed and the output does
    // not yet exist. The same pin must still cover the snapshot buffer.
    if (no_replace) {
      // The caller knows this address before mmap returns. Replace
      // the installed view while the alias is still being retired.
      EXPECT_EQ(mmap(range, page, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0),
                range);
    }
    if (output) {
      check_child_ownership(owns, false);
    }
  }
  WorkerSyscall reader;
  std::jthread reading([&] {
    reader.attach();
    block_registry_on_fifo(path.c_str());
  });
  EXPECT_NE(reader.wait_for(SYS_openat, true), -1);
  if (waiting.joinable()) {
    gate.arrive_and_wait();
    while (!resumed.load()) {
      std::this_thread::yield();
    }
    EXPECT_NE(blocked.wait_for(SYS_futex), -1);
    EXPECT_EQ(pthread_kill(waiting.native_handle(), SIGSYS), 0);
    // Retirement cleanup needs the mutex held by the FIFO reader.
    if (!mapping && where != ObserverWait::Retirement) {
      waiting.join();
    }
  }
  const pid_t child = fork();
  if (!child) {
    const int writer = syscall(SYS_openat, AT_FDCWD, fifo.c_str(), O_WRONLY, 0);
    const bool released = writer >= 0 && unlink(fifo.c_str()) == 0;
    _exit(released && !owns() ? 0 : 1);
  }
  ASSERT_GT(child, 0);
  reading.join();
  if (waiting.joinable()) {
    waiting.join();
  }
  EXPECT_FALSE(returned);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  EXPECT_EQ(status, 0);
  if (mapping) {
    EXPECT_EQ(close(file), 0);
    std::ifstream maps("/proc/self/maps");
    ASSERT_TRUE(maps.good());
    unsigned views = 0;
    for (std::string line; std::getline(maps, line);) {
      if (line.find("/memfd:rocjitsu_exit_view ") != std::string::npos) {
        ++views;
      }
    }
    EXPECT_TRUE(maps.eof());
    EXPECT_EQ(views, fixed && !no_replace ? 1u : 0u);
    if (no_replace) {
      EXPECT_EQ(mprotect(range, page, PROT_READ), 0);
    }
    if (fixed) {
      EXPECT_EQ(munmap(range, page), 0);
    }
  } else if (remap) {
    EXPECT_EQ(munmap(range, alignment + 2 * page), 0);
  }
  EXPECT_EQ(close(directory), 0);
}

TEST(InterposerFreshForkTest, BlockedObserverBoundsFork) {
  check_blocked_observer(ObserverWait::None);
}

static void check_interrupted_mapping(bool shared) {
  using Hold = void (*)(void (*)(void *), void *);
  const auto hold =
      reinterpret_cast<Hold>(dlsym(RTLD_DEFAULT, shared ? "rj_interposer_test_hold_shared_mappings"
                                                        : "rj_interposer_test_hold_mappings"));
  ASSERT_NE(hold, nullptr);
  const int file = make_sized_memfd(4096);
  ASSERT_GE(file, 0);
  // A leaked alias also retains the original open description's lock.
  const int other = open(("/proc/self/fd/" + std::to_string(file)).c_str(), O_RDONLY | O_CLOEXEC);
  ASSERT_GE(other, 0);
  ASSERT_EQ(flock(file, LOCK_EX | LOCK_NB), 0);
  WorkerSyscall blocked;
  std::barrier gate(2);
  std::atomic<bool> resumed{false};
  bool returned = false;
  std::jthread mapping([&] {
    blocked.attach();
    gate.arrive_and_wait();
    resumed.store(true);
    void *view = mmap(nullptr, 4096, PROT_READ, MAP_SHARED, file, 0);
    returned = true;
    if (view != MAP_FAILED) {
      munmap(view, 4096);
    }
  });
  auto interrupt = [&] {
    gate.arrive_and_wait();
    while (!resumed.load()) {
      std::this_thread::yield();
    }
    EXPECT_NE(blocked.wait_for(SYS_futex), -1);
    EXPECT_EQ(pthread_kill(mapping.native_handle(), SIGSYS), 0);
    // A competing writer need not release its lock. Once admitted,
    // the mapping drains all readers before delivering the signal.
    if (!shared) {
      mapping.join();
    }
  };
  hold([](void *arg) { (*static_cast<decltype(interrupt) *>(arg))(); }, &interrupt);
  if (shared) {
    mapping.join();
  }
  EXPECT_FALSE(returned);
  // A fresh child has a new lock. Reacquire the parent's writer
  // as well to detect a shard stranded by the interrupted mapper.
  void *view = mmap(nullptr, 4096, PROT_READ, MAP_SHARED, file, 0);
  ASSERT_NE(view, MAP_FAILED);
  EXPECT_EQ(munmap(view, 4096), 0);
  EXPECT_EQ(close(file), 0);
  EXPECT_EQ(flock(other, LOCK_EX | LOCK_NB), 0);
  EXPECT_EQ(close(other), 0);
  check_fresh_child_startup();
}

static void check_fifo_open_interrupted_by_returning_handler() {
  rocjitsu::test::ScopedTempDirectory dir;
  ASSERT_TRUE(dir.initialize("rj-fifo-interrupt-"));
  const auto fifo = dir.path() + "/maps";
  ASSERT_EQ(mkfifo(fifo.c_str(), 0600), 0);
  struct sigaction action {
  }, previous{};
  action.sa_handler = +[](int) {};
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGUSR1, &action, &previous), 0);
  WorkerSyscall blocked;
  std::promise<int> result;
  auto returned = result.get_future();
  std::jthread reader([&] {
    blocked.attach();
    const int fd = open(("/proc/self/root" + fifo).c_str(), O_RDONLY | O_CLOEXEC);
    result.set_value(fd < 0 ? errno : 0);
    if (fd >= 0) {
      close(fd);
    }
  });
  EXPECT_NE(blocked.wait_for(SYS_openat), -1);
  EXPECT_EQ(pthread_kill(reader.native_handle(), SIGUSR1), 0);
  if (returned.wait_for(std::chrono::seconds(2)) != std::future_status::ready) {
    ADD_FAILURE() << "FIFO probe retried an interrupted wait";
    // Supply a writer and prevent a second open after EOF.
    const int writer = syscall(SYS_openat, AT_FDCWD, fifo.c_str(), O_RDWR | O_NONBLOCK, 0);
    EXPECT_GE(writer, 0);
    EXPECT_EQ(unlink(fifo.c_str()), 0);
    if (writer >= 0) {
      syscall(SYS_close, writer);
    }
  }
  reader.join();
  EXPECT_EQ(returned.get(), EINTR);
  EXPECT_EQ(sigaction(SIGUSR1, &previous, nullptr), 0);
}

// Force exit during a real FIFO observation with a vacant standard
// slot and a pending replacement on another stack.
static void check_interrupted_fifo_open() {
  ProcInputFixture fixture;
  const auto on_fd = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  ASSERT_NE(on_fd, nullptr);
  rocjitsu::test::ScopedTempDirectory dir;
  ASSERT_TRUE(dir.initialize("rj-guard-"));
  ASSERT_EQ(mkfifo((dir.path() + "/maps").c_str(), 0600), 0);
  const auto path = "/proc/self/root" + dir.path() + "/maps";
  const int saved = dup(STDIN_FILENO);
  ASSERT_GE(saved, 0);
  const int source = make_sized_memfd(4096);
  ASSERT_GE(source, 0);
  FILE *stream = fopen("/dev/null", "r");
  ASSERT_NE(stream, nullptr);
  const int target = fileno(stream);
  std::barrier gate(2);
  std::jthread redirect([&] {
    on_fd(
        [](int, void *arg) {
          auto &g = *static_cast<std::barrier<> *>(arg);
          g.arrive_and_wait();
          g.arrive_and_wait();
        },
        &gate);
    EXPECT_EQ(dup2(source, target), target);
  });
  gate.arrive_and_wait();
  WorkerSyscall blocked;
  std::jthread opener([&] {
    blocked.attach();
    EXPECT_EQ(close(STDIN_FILENO), 0);
    (void)open(path.c_str(), O_RDONLY | O_CLOEXEC);
  });
  EXPECT_NE(blocked.wait_for(SYS_ppoll), -1);
  // The private input is already owned. No guard remains while
  // waiting for a writer, and exit must retire the read end.
  EXPECT_EQ(syscall(SYS_fcntl, STDIN_FILENO, F_GETFD), -1);
  EXPECT_EQ(errno, EBADF);
  EXPECT_EQ(pthread_kill(opener.native_handle(), SIGSYS), 0);
  opener.join();
  EXPECT_EQ(syscall(SYS_openat, AT_FDCWD, path.c_str(), O_WRONLY | O_NONBLOCK | O_CLOEXEC, 0), -1);
  EXPECT_EQ(errno, ENXIO);
  const long result = syscall(SYS_fcntl, STDIN_FILENO, F_GETFD);
  const int error = errno;
  EXPECT_EQ(result, -1);
  EXPECT_EQ(error, EBADF);
  // A stale creating_ record would prevent the stream from closing.
  EXPECT_EQ(fclose(stream), 0);
  gate.arrive_and_wait();
  redirect.join();
  EXPECT_EQ(close(target), 0);
  EXPECT_EQ(close(source), 0);
  EXPECT_EQ(dup2(saved, STDIN_FILENO), STDIN_FILENO);
  EXPECT_EQ(close(saved), 0);
  check_fresh_child_startup();
}

// Aligned ordinary files must still map without consulting a filesystem
// server. Trap fstatfs in just the mapper while SIGSYS exits that thread.
static void check_aligned_file_mapping() {
  constexpr size_t alignment = 2U << 20;
  const size_t page = static_cast<size_t>(getpagesize());
  const int file = make_sized_memfd(page);
  ASSERT_GE(file, 0);
  void *view = MAP_FAILED;
  std::jthread mapper([&] {
    sock_filter filter[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_fstatfs, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRAP),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    sock_fprog program{static_cast<unsigned short>(std::size(filter)), filter};
    ASSERT_EQ(prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), 0);
    ASSERT_EQ(prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program), 0);
    auto *space = static_cast<char *>(
        mmap(nullptr, 2 * alignment, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    ASSERT_NE(space, MAP_FAILED);
    void *aligned = space + (-reinterpret_cast<uintptr_t>(space) % alignment);
    ASSERT_EQ(munmap(space, 2 * alignment), 0);
    view = mmap(aligned, page, PROT_READ, MAP_PRIVATE, file, 0);
    EXPECT_EQ(view, aligned);
  });
  mapper.join();
  EXPECT_NE(view, MAP_FAILED);
  if (view != MAP_FAILED) {
    EXPECT_EQ(munmap(view, page), 0);
  }
  EXPECT_EQ(close(file), 0);
}

TEST(InterposerFreshForkTest, ExitedObserverAllowsChildStartup) {
  struct sigaction action {
  }, previous{};
  action.sa_handler = +[](int) { pthread_exit(nullptr); };
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSYS, &action, &previous), 0);
  for (auto wait :
       {ObserverWait::Input, ObserverWait::Remap, ObserverWait::Recheck, ObserverWait::Retirement,
        ObserverWait::Output, ObserverWait::Stream, ObserverWait::Mapping, ObserverWait::FixedClose,
        ObserverWait::NoReplaceClose, ObserverWait::MappingClose, ObserverWait::HugeClose}) {
    SCOPED_TRACE(static_cast<int>(wait));
    check_blocked_observer(wait);
    check_fresh_child_startup();
  }
  check_aligned_file_mapping();
  check_interrupted_mapping(false);
  check_interrupted_mapping(true);
  check_interrupted_fifo_open();
  check_fifo_open_interrupted_by_returning_handler();
  EXPECT_EQ(sigaction(SIGSYS, &previous, nullptr), 0);
}

#ifdef __GLIBC__
enum class FlushReader {
  Maps,
  BufferedMaps,
  Isolated,
  BusyRegistry,
  BusyOutput,
  Redirect,
  FailedPins
};

static void check_fork_during_flush(FlushReader mode) {
  const bool failed_pins = mode == FlushReader::FailedPins;
  // libc takes the stream list lock during fork. A writer holding
  // it across fflush(nullptr) may need another thread to dup and
  // drain the pipe. The preparatory hook must allow that operation.
  int ends[2];
  ASSERT_EQ(pipe(ends), 0);
  const int size = fcntl(ends[1], F_GETPIPE_SZ);
  ASSERT_GT(size, 0);
  std::vector<char> bytes(size);
  ASSERT_EQ(write(ends[1], bytes.data(), size), size);
  FILE *out = fdopen(ends[1], "w");
  ASSERT_NE(out, nullptr);
  ASSERT_EQ(setvbuf(out, nullptr, _IOFBF, 4096), 0);
  ASSERT_GE(fputs("fork", out), 0);
  const auto on_fd = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_next_fd"));
  ASSERT_NE(on_fd, nullptr);
  const bool busy_output = mode == FlushReader::BusyOutput;
  const bool isolated = mode == FlushReader::Isolated;
  const bool buffered = mode == FlushReader::BufferedMaps || busy_output || isolated;
  const bool busy = mode == FlushReader::BusyRegistry || busy_output;
  std::atomic<bool> prepared{false};
  rocjitsu::test::ScopedTempDirectory dir;
  std::string fifo, proc_fifo, marked;
  if (busy || buffered || mode == FlushReader::Maps) {
    ASSERT_TRUE(dir.initialize("rj-fork-maps-"));
    marked = (isolated ? "/proc/thread-self/root" : "/proc/self/root") + dir.path() + "/maps";
    if (busy) {
      fifo = dir.path() + "/smaps";
      proc_fifo = "/proc/self/root" + fifo;
      ASSERT_EQ(mkfifo(fifo.c_str(), 0600), 0);
    }
    if (!busy || buffered) {
      std::ofstream input(dir.path() + "/maps");
      input << "/memfd:rocjitsu_remote_kfd (deleted)\n";
      if (buffered && !busy) {
        input << std::string(4U << 20, ' ');
      }
      input.close();
      ASSERT_TRUE(input.good());
    }
  }
  WorkerSyscall writer, parent;
  std::barrier gate(2);
  pid_t pid = -1;
  auto run_fork = [&] {
    parent.attach();
    gate.arrive_and_wait();
    gate.arrive_and_wait();
#ifdef RJ_TEST_ASAN
    // ASan locks its allocator and thread registry before libc locks the
    // stream list. Take the same stream lock just after rocjitsu prepares
    // the fork, while the pipe reader can still allocate and start workers.
    if (mode == FlushReader::Redirect || failed_pins)
      on_fd([](int, void *) { fflush(nullptr); }, nullptr);
#endif
    if (buffered || busy)
      on_fd([](int, void *arg) { static_cast<std::atomic<bool> *>(arg)->store(true); }, &prepared);
    pid = fork();
    if (!pid) {
      if (busy) {
        const int fd = syscall(SYS_openat, AT_FDCWD, fifo.c_str(), O_WRONLY, 0);
        _exit(fd >= 0 && unlink(fifo.c_str()) == 0 ? 0 : 2);
      }
      if (failed_pins) {
        const int kfd = open_kfd();
        _exit(kfd >= 0 && kfd_version_ok(kfd) && close(kfd) == 0 ? 0 : 1);
      }
      _exit(0);
    }
  };
  std::jthread forking;
  auto start_fork = [&] {
    forking = std::jthread(run_fork);
    gate.arrive_and_wait();
  };
  // Without statmount the syscall probe is an unknown file. Open
  // it only after the isolated worker has copied its table.
  if (!isolated) {
    start_fork();
  }
  // Use a new thread with a cold allocator cache. Start it before
  // ASan locks its thread registry and let it drain the pipe itself.
  std::barrier read_gate(2);
  std::jthread maps_reader;
  bool read_maps = false;
  int marked_error = 0;
  int full_error = 0;
  WorkerSyscall blocked_open, blocked_output;
  std::atomic<bool> resumed{false};
  std::jthread opener;
  if (buffered || busy) {
    auto borrow = reinterpret_cast<FdHook>(dlsym(RTLD_DEFAULT, "rj_interposer_test_borrowed"));
    ASSERT_NE(borrow, nullptr);
    struct rlimit previous {};
    ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &previous), 0);
    maps_reader = std::jthread([&, previous, borrow] {
      bool paused = false;
      auto pause = [&] {
        paused = true;
        if (isolated) {
          EXPECT_EQ(setrlimit(RLIMIT_NOFILE, &previous), 0);
        }
        read_gate.arrive_and_wait();
        read_gate.arrive_and_wait();
        resumed.store(true);
      };
      if (buffered) {
        // Pause with a full buffer and no live input descriptor.
        if (busy_output) {
          blocked_output.attach();
        }
        if (isolated) {
          // Stop after an isolated open but before the read. The worker
          // and expanded task path must survive the prepare deadline.
          auto full = previous;
          full.rlim_cur = 3;
          EXPECT_EQ(setrlimit(RLIMIT_NOFILE, &full), 0);
          borrow(
              [](int fd, void *arg) {
                EXPECT_EQ(fd, 0);
                (*static_cast<decltype(pause) *>(arg))();
              },
              &pause);
        } else {
          on_fd([](int, void *arg) { (*static_cast<decltype(pause) *>(arg))(); }, &pause);
        }
      } else {
        read_gate.arrive_and_wait();
      }
      const int fd = open(buffered ? marked.c_str() : "/proc/self/maps", O_RDONLY | O_CLOEXEC);
      marked_error = fd < 0 ? errno : 0;
      if (isolated && !paused) {
        ADD_FAILURE() << "isolated maps open failed with " << marked_error;
        pause();
      }
      read_maps = read(ends[0], bytes.data(), size) == size;
      if (fd >= 0) {
        close(fd);
      }
    });
    if (buffered) {
      read_gate.arrive_and_wait();
    }
    if (busy) {
      opener = std::jthread([&] {
        blocked_open.attach();
        block_registry_on_fifo(proc_fifo.c_str());
      });
      EXPECT_NE(blocked_open.wait_for(SYS_openat, true), -1);
    }
  } else if (mode == FlushReader::Maps) {
    maps_reader = std::jthread([&] {
      read_gate.arrive_and_wait();
      const int maps = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
      read_maps = maps >= 0 && close(maps) == 0;
      // A marked snapshot needs memory. A full table needs a worker.
      // Neither may wait on the runtime before the pipe is drained.
      const auto try_maps = [](const char *path) {
        const int fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
          return errno;
        }
        close(fd);
        return 0;
      };
      marked_error = try_maps(marked.c_str());
      rocjitsu::test::set_syscall_error(SYS_openat, EMFILE);
      full_error = try_maps("/proc/self/maps");
      read_maps = read(ends[0], bytes.data(), size) == size && read_maps;
    });
  }
  if (isolated) {
    start_fork();
  }
  std::jthread flushing([&] {
    writer.attach();
    fflush(nullptr);
  });
  const auto blocked = writer.wait_for(SYS_write);
  if (busy_output) {
    // Enter snapshot creation before fork. Its registry wait must
    // notice the fork and let this reader drain the blocked flush.
    read_gate.arrive_and_wait();
    while (!resumed.load()) {
      std::this_thread::yield();
    }
    EXPECT_NE(blocked_output.wait_for(SYS_futex), -1);
  }
  gate.arrive_and_wait();
  // Wait past the private registry deadline for libc's stream lock.
  if (buffered || busy) {
    while (!prepared.load()) {
      std::this_thread::yield();
    }
  }
  const bool waiting = busy_output || parent.wait_for(SYS_futex) != -1;
  const auto redirect = [&] {
    if (failed_pins) {
      // Refuse an isolated copy. A shared probe of a vanished task
      // installs no private file and must leave this child usable.
      const int device = open("/dev/random", O_RDONLY | O_CLOEXEC);
      EXPECT_GE(device, 0);
      const int maps = open("/proc/self/task/2147483647/maps", O_RDONLY | O_CLOEXEC);
      const int error = errno;
      EXPECT_EQ(maps, -1);
      EXPECT_EQ(error, ENOENT);
      EXPECT_EQ(close(device), 0);
      // A full table can still map an ordinary file without a duplicate.
      const int file = make_sized_memfd(4096);
      EXPECT_GE(file, 0);
      rocjitsu::test::set_syscall_error(SYS_fcntl, EMFILE, F_DUPFD_CLOEXEC);
      void *page = mmap(nullptr, 4096, PROT_READ, MAP_PRIVATE, file, 0);
      EXPECT_NE(page, MAP_FAILED);
      if (page != MAP_FAILED) {
        EXPECT_EQ(munmap(page, 4096), 0);
      }
      EXPECT_EQ(close(file), 0);
      return dup(ends[0]);
    }
    const int file = make_sized_memfd(4096);
    EXPECT_GE(file, 0);
    const int other = open(("/proc/self/fd/" + std::to_string(file)).c_str(), O_RDWR | O_CLOEXEC);
    EXPECT_GE(other, 0);
    EXPECT_EQ(flock(file, LOCK_EX | LOCK_NB), 0);
    void *page = mmap(nullptr, 4096, PROT_READ, MAP_PRIVATE, file, 0);
    EXPECT_NE(page, MAP_FAILED);
    if (page != MAP_FAILED) {
      EXPECT_EQ(munmap(page, 4096), 0);
    }
    EXPECT_EQ(close(file), 0);
    // A mapping pin must not retain the application's lock across fork.
    EXPECT_EQ(flock(other, LOCK_EX | LOCK_NB), 0);
    EXPECT_EQ(close(other), 0);
    const int maps = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
    EXPECT_GE(maps, 0);
    EXPECT_EQ(close(maps), 0);
    const int directory = open("/proc/self", O_PATH | O_CLOEXEC);
    EXPECT_GE(directory, 0);
    const std::string path = "/proc/thread-self/fd/" + std::to_string(directory) + "/maps";
    const int relative = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    EXPECT_GE(relative, 0);
    EXPECT_EQ(close(relative), 0);
    EXPECT_EQ(close(directory), 0);
    return dup(ends[0]);
  };
  std::future<int> reader;
  if (maps_reader.joinable()) {
    if (!busy_output) {
      read_gate.arrive_and_wait();
    }
    maps_reader.join();
    EXPECT_TRUE(read_maps);
    EXPECT_EQ(marked_error, EAGAIN);
    if (mode == FlushReader::Maps) {
      EXPECT_EQ(full_error, EAGAIN);
    }
  } else {
    reader = std::async(std::launch::async, redirect);
    EXPECT_EQ(reader.wait_for(std::chrono::seconds(3)), std::future_status::ready);
    EXPECT_EQ(read(ends[0], bytes.data(), size), size);
  }
  flushing.join();
  forking.join();
  if (opener.joinable()) {
    opener.join();
  }
  EXPECT_EQ(blocked, ends[1]);
  EXPECT_TRUE(waiting);
  if (reader.valid()) {
    EXPECT_EQ(close(reader.get()), 0);
  }
  EXPECT_EQ(fclose(out), 0);
  EXPECT_EQ(close(ends[0]), 0);
  ASSERT_GT(pid, 0);
  int result = 0;
  ASSERT_EQ(waitpid(pid, &result, 0), pid);
  ASSERT_TRUE(WIFEXITED(result));
  EXPECT_EQ(WEXITSTATUS(result), 0);
}
#endif

// This separately exercises integration under mapping traffic. HostMappingLockTest
// guarantees that a vanished thread holds the inherited lock when it is reset.
// Exercise the installed interposer without test hooks. Run mapping traffic
// across a fork, then require a fresh child to initialize after it drains.
TEST(InterposerFreshForkTest, ConcurrentMappingsPreserveIndependentChildBackends) {
  const int file = make_sized_memfd(4096);
  ASSERT_GE(file, 0);
  std::barrier started(2);
  std::jthread mapper([&](std::stop_token stop) {
    bool first = true;
    do {
      void *page = mmap(nullptr, 4096, PROT_READ, MAP_SHARED, file, 0);
      if (std::exchange(first, false)) {
        started.arrive_and_wait();
      }
      ASSERT_NE(page, MAP_FAILED);
      EXPECT_EQ(munmap(page, 4096), 0);
    } while (!stop.stop_requested());
  });
  started.arrive_and_wait();
  const auto start = std::chrono::steady_clock::now();
  const pid_t child = fork();
  if (!child) {
    alarm(10);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const int kfd = open_kfd();
    if (kfd < 0) {
      _exit(errno == ENODEV && elapsed >= std::chrono::milliseconds(100) ? 0 : 1);
    }
    _exit(kfd_version_ok(kfd) && close(kfd) == 0 ? 0 : 2);
  }
  mapper.request_stop();
  mapper.join();
  ASSERT_GT(child, 0);
  int status = 0;
  EXPECT_EQ(waitpid(child, &status, 0), child);
  EXPECT_EQ(status, 0);
  EXPECT_EQ(close(file), 0);
  check_fresh_child_startup();
}

TEST(InterposerFreshForkTest, ConcurrentMappingsDrainPendingPins) {
  ProcInputFixture fixture;
#ifdef __GLIBC__
  rocjitsu::test::close_inherited_test_log();
  check_fork_during_flush(FlushReader::Maps);
  check_fork_during_flush(FlushReader::BufferedMaps);
  check_fork_during_flush(FlushReader::Isolated);
  check_fork_during_flush(FlushReader::BusyRegistry);
  check_fork_during_flush(FlushReader::BusyOutput);
  check_fork_during_flush(FlushReader::Redirect);
  check_fork_during_flush(FlushReader::FailedPins);
#endif
  // A pending cancellation on the native close of an ordinary mmap
  // pin must not leave fork waiting for a worker that has already exited.
  const int host = make_sized_memfd(4096);
  ASSERT_GE(host, 0);
  check_cancelled_mapping(host, /*require_mapping=*/true);
  ASSERT_EQ(close(host), 0);
  check_fresh_fork_backends(/*concurrent_mappings=*/true);
}

TEST(InterposerAttachTest, MissingSelectedDaemonDoesNotOpenLocalBackend) {
  errno = 0;
  int kfd = open_kfd();
  if (kfd >= 0) {
    close(kfd);
  }
  EXPECT_LT(kfd, 0) << "explicit attach must not fall back to a local backend";
  EXPECT_NE(errno, 0);
}

// After GPU initialization, local mode supports fork-then-exec only: state lives in
// this address space, and a driver call holds private driver locks for its whole
// duration -- sometimes across a blocking wait -- so no atfork prepare handler could
// drain them without risking hanging fork() itself. Children of a parent that
// used a backend are rejected by an immutable owner PID checked at the top of
// every interposed entry point, before any inherited lock, container or pointer.
//
// These cover the contract from a MULTITHREADED parent, which is the case that
// previously deadlocked: the child must reach exec (or _exit) without ever touching
// inherited state.

// A forked child must NOT silently fall through to the host's real GPU. If this box
// has a real /dev/kfd, passing the open through to libc would move the child off the
// emulator and onto real hardware -- worse than any error. It must fail closed.
TEST(InterposerForkTest, ChildRefusesGpuEndpointsBeforeExec) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));

  const pid_t child = fork();
  ASSERT_GE(child, 0) << "fork failed: " << std::strerror(errno);
  if (child == 0) {
    alarm(10);
    // Must fail, and must not hand back a real-hardware descriptor.
    int child_kfd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    if (child_kfd >= 0) {
      _exit(10); // opened something -- emulator or host -- both wrong here.
    }
    if (errno != ENODEV) {
      _exit(11);
    }
    // Ordinary filesystem work still passes through normally.
    int devnull = open("/dev/null", O_RDONLY | O_CLOEXEC);
    if (devnull < 0) {
      _exit(12);
    }
    close(devnull);
    _exit(0);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status)) << "child did not exit cleanly";
  EXPECT_EQ(WEXITSTATUS(status), 0)
      << "10=GPU endpoint opened in child, 11=wrong errno, 12=ordinary open broken";
  EXPECT_EQ(close(kfd), 0);
}

// A textual path check is not enough: /dev//kfd, /dev/./kfd, a cwd-relative
// openat(dirfd, "kfd", ...) and freopen() all reach the same device node by a
// different spelling. The child-side classifier resolves target IDENTITY instead, so
// every spelling must be refused. A leak here silently moves the child onto real
// hardware on any box that has a physical KFD.
TEST(InterposerForkTest, ChildRefusesEveryGpuEndpointSpelling) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));

  const pid_t child = fork();
  ASSERT_GE(child, 0) << "fork failed: " << std::strerror(errno);
  if (child == 0) {
    alarm(10);
    auto refused = [](int fd) {
      if (fd >= 0) {
        close(fd);
        return false;
      }
      return errno == ENODEV;
    };
    if (!refused(open("/dev/kfd", O_RDWR | O_CLOEXEC))) {
      _exit(20);
    }
    if (!refused(open("/dev//kfd", O_RDWR | O_CLOEXEC))) {
      _exit(21);
    }
    if (!refused(open("/dev/./kfd", O_RDWR | O_CLOEXEC))) {
      _exit(22);
    }
    int devdir = open("/dev", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (devdir < 0) {
      _exit(23);
    }
    if (!refused(openat(devdir, "kfd", O_RDWR | O_CLOEXEC))) {
      _exit(24);
    }
    close(devdir);
    // A refused freopen must still CLOSE the caller's original stream. POSIX freopen
    // closes it first and does so even when opening the replacement fails, so
    // returning ENODEV while leaving it live would keep a descriptor alive past a
    // failed freopen -- and past the exec that follows. Use a throwaway stream rather
    // than stdin so the check is observable.
    FILE *victim = fopen("/dev/null", "r");
    if (!victim) {
      _exit(25);
    }
    const int victim_fd = fileno(victim);
    errno = 0;
    if (freopen("/dev/kfd", "r", victim) != nullptr) {
      _exit(26);
    }
    if (errno != ENODEV) {
      _exit(27);
    }
    if (fcntl(victim_fd, F_GETFD) >= 0) {
      _exit(28); // original descriptor outlived a failed freopen.
    }
    // Ordinary character devices must still work -- the classifier refuses GPU
    // nodes, not every device.
    int devnull = open("/dev/null", O_RDONLY | O_CLOEXEC);
    if (devnull < 0) {
      _exit(29);
    }
    close(devnull);
    _exit(0);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0)
      << "20-24=a GPU endpoint spelling was not refused, 25=setup, 26/27=freopen "
      << "leaked, 28=refused freopen left the original stream open, 29=ordinary "
      << "device open broken";
  EXPECT_EQ(close(kfd), 0);
}

// Both tests above only prove anything on a box that HAS the device node they name:
// the child-side classifier resolved identity by stat()ing the target, so on a host
// with no /dev/kfd and no render nodes -- CI, and any pure-emulation deployment --
// it classified nothing and every spelling fell through to libc with ENOENT. The
// parent does not work that way: it synthesizes GPU endpoints by spelling, so it
// serves an emulated endpoint whether or not the host has a matching node, and the
// child's contract must not quietly depend on the box having hardware.
//
// Pin that with an endpoint this host does NOT have, which reaches the same branch
// on every box rather than only on bare ones.
TEST(InterposerForkTest, ChildRefusesAnEmulatedEndpointTheHostDoesNotHave) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));

  // First render minor with no node on this host. DRM allocates them from 128.
  std::string absent;
  for (unsigned minor = 128; minor < 256; ++minor) {
    std::string candidate = "/dev/dri/renderD" + std::to_string(minor);
    struct stat st {};
    if (stat(candidate.c_str(), &st) != 0) {
      absent = std::move(candidate);
      break;
    }
  }
  if (absent.empty()) {
    GTEST_SKIP() << "every render minor 128-255 exists on this host";
  }

  const std::string node = absent.substr(absent.rfind('/') + 1);
  // The same node reached by every spelling ChildRefusesEveryGpuEndpointSpelling
  // uses, so the absent-node path is held to the same contract as the present one.
  // With no node to resolve, the classifier has to normalize these itself, and that
  // normalization is only reachable here.
  const std::string doubled = "/dev/dri//" + node;
  const std::string dotted = "/dev/dri/./" + node;
  const std::string parented = "/dev/dri/../dri/" + node;

  const pid_t child = fork();
  ASSERT_GE(child, 0) << "fork failed: " << std::strerror(errno);
  if (child == 0) {
    alarm(10);
    auto refused = [](int fd) {
      if (fd >= 0) {
        close(fd);
        return false;
      }
      return errno == ENODEV;
    };
    if (!refused(open(absent.c_str(), O_RDWR | O_CLOEXEC))) {
      _exit(30);
    }
    if (!refused(open(doubled.c_str(), O_RDWR | O_CLOEXEC))) {
      _exit(31);
    }
    if (!refused(open(dotted.c_str(), O_RDWR | O_CLOEXEC))) {
      _exit(32);
    }
    if (!refused(open(parented.c_str(), O_RDWR | O_CLOEXEC))) {
      _exit(33);
    }
    int dridir = open("/dev/dri", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dridir >= 0) {
      // Relative to a dirfd there is no absolute name to inspect at all, so this
      // is the spelling that proves the classifier resolves rather than matches.
      if (!refused(openat(dridir, node.c_str(), O_RDWR | O_CLOEXEC))) {
        _exit(34);
      }
      close(dridir);
    }
    // A path that merely does not exist must still report ENOENT: the fallback
    // matches the endpoints the parent synthesizes, not everything absent.
    if (open("/dev/dri/definitely-not-a-render-node", O_RDWR | O_CLOEXEC) >= 0) {
      _exit(35);
    }
    if (errno != ENOENT) {
      _exit(36);
    }
    _exit(0);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status)) << "child did not exit cleanly";
  EXPECT_EQ(WEXITSTATUS(status), 0)
      << "30-34=an absent GPU endpoint spelling was not refused with ENODEV, "
      << "35/36=an ordinary missing path stopped reporting ENOENT";
  EXPECT_EQ(close(kfd), 0);
}

// The classifier's stated rule is that an unclassifiable target is treated AS a GPU
// endpoint -- a child getting ENODEV on some unrelated node costs far less than a
// child silently acquiring real hardware. Both classifiers have a give-up path, and
// a give-up that answered "not a GPU endpoint" would be a silent fail-OPEN.
//
// A path too long to resolve reaches exactly that: no node to stat, and no absolute
// spelling to compare, so neither classifier can decide. libc alone would answer
// ENAMETOOLONG; the contract says refuse instead.
TEST(InterposerForkTest, ChildFailsClosedOnAnUnclassifiablePath) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));

  // Well past PATH_MAX, so resolution cannot produce a comparable absolute path.
  const std::string overlong = "/" + std::string(PATH_MAX + 64, 'x');

  rocjitsu::test::ScopedTempDirectory directory;
  ASSERT_TRUE(directory.initialize("rj-missing-"));
  const std::string missing = directory.path() + "/missing";

  const pid_t child = fork();
  ASSERT_GE(child, 0) << "fork failed: " << std::strerror(errno);
  if (child == 0) {
    alarm(10);
    int fd = open(overlong.c_str(), O_RDWR | O_CLOEXEC);
    if (fd >= 0) {
      close(fd);
      _exit(40);
    }
    if (errno != ENODEV) {
      _exit(41);
    }
    // ...and a path that IS classifiable still reports its own error, so failing
    // closed has not swallowed ordinary errno reporting.
    if (open(missing.c_str(), O_RDONLY | O_CLOEXEC) >= 0) {
      _exit(42);
    }
    if (errno != ENOENT) {
      _exit(43);
    }
    _exit(0);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status)) << "child did not exit cleanly";
  EXPECT_EQ(WEXITSTATUS(status), 0)
      << "40=an unclassifiable path was opened, 41=it was not refused with ENODEV "
      << "(fail-open), 42/43=a classifiable missing path stopped reporting ENOENT";
  EXPECT_EQ(close(kfd), 0);
}

// The descriptor an application receives must carry NO real-hardware authority.
// Under fork-then-exec the interposer passes a child's ioctl/dup/dup2/fcntl straight
// to libc, so if the app fd were a real /dev/kfd duplicate a child could drive real
// hardware through it -- and dup2() it to a fresh number, clearing FD_CLOEXEC, to
// carry that authority across the exec that was supposed to sanitize the process.
// Both drivers therefore hand out synthetic descriptors and keep any real device fd
// strictly private.
TEST(InterposerForkTest, AppDescriptorCarriesNoRealHardwareAuthority) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));

  auto is_real_gpu = [](int fd) {
    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISCHR(st.st_mode)) {
      return false;
    }
    struct stat kfd_st {};
    if (::stat("/dev/kfd", &kfd_st) == 0 && st.st_rdev == kfd_st.st_rdev) {
      return true;
    }
    return major(st.st_rdev) == 226u;
  };

  EXPECT_FALSE(is_real_gpu(kfd))
      << "the application-facing KFD descriptor must be synthetic, not a real device";

  const pid_t child = fork();
  ASSERT_GE(child, 0) << "fork failed: " << std::strerror(errno);
  if (child == 0) {
    alarm(10);
    // Laundering the inherited descriptor must not produce hardware authority.
    int laundered = dup2(kfd, 200);
    if (laundered >= 0) {
      struct stat st {};
      if (::fstat(200, &st) == 0 && S_ISCHR(st.st_mode)) {
        struct stat kfd_st {};
        if ((::stat("/dev/kfd", &kfd_st) == 0 && st.st_rdev == kfd_st.st_rdev) ||
            major(st.st_rdev) == 226u) {
          _exit(40); // real GPU authority survived into the child.
        }
      }
    }
    _exit(0);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0)
      << "40=a real GPU descriptor was inherited and laundered across dup2";
  EXPECT_EQ(close(kfd), 0);
}

// Making the APPLICATION-facing descriptor synthetic is not enough on its own:
// fork() copies the whole descriptor table, so a hardware-backed guest's PRIVATE
// real /dev/kfd is inherited too, and a child can find it by walking /proc/self/fd.
// Child pass-through paths therefore check descriptor IDENTITY, refusing operations
// on any real GPU fd rather than trusting the path used to obtain it.
//
// This is a cooperative, API-level contract, not a security boundary -- a child
// issuing raw syscalls is out of reach of interposition -- but it stops the
// realistic failure: inheriting hardware by accident and laundering it across exec.
TEST(InterposerForkTest, ChildRefusesOperationsOnInheritedRealGpuDescriptors) {
  // card0 is a real DRM device the interposer does not synthesize, so the parent
  // genuinely hands real GPU authority to the child -- the same shape as a hardware
  // guest's private KFD descriptor.
  int real_gpu = ::open("/dev/dri/card0", O_RDWR | O_CLOEXEC);
  if (real_gpu < 0) {
    GTEST_SKIP() << "no real DRM device available to inherit";
  }

  const pid_t child = fork();
  ASSERT_GE(child, 0) << "fork failed: " << std::strerror(errno);
  if (child == 0) {
    alarm(10);
    auto refused = [](int rc) { return rc < 0 && errno == ENODEV; };
    if (!refused(ioctl(real_gpu, 0, 0))) {
      _exit(50); // operated real hardware through an inherited descriptor.
    }
    if (!refused(dup(real_gpu))) {
      _exit(51);
    }
    if (!refused(dup2(real_gpu, 210))) {
      _exit(52); // dup2 also strips FD_CLOEXEC, so this is the exec-laundering route.
    }
    if (!refused(fcntl(real_gpu, F_DUPFD_CLOEXEC, 0))) {
      _exit(53);
    }
    _exit(0);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0)
      << "50=ioctl, 51=dup, 52=dup2, 53=F_DUPFD each allowed on an inherited real "
      << "GPU descriptor";
  EXPECT_EQ(close(real_gpu), 0);
}

// Duplication is not the only way to launder an inherited descriptor past exec:
// clearing FD_CLOEXEC on the descriptor already held does it with no dup at all.
// The child gate must cover both, while leaving harmless fcntl use working.
TEST(InterposerForkTest, ChildCannotLaunderInheritedGpuFdAcrossExec) {
  int real_gpu = ::open("/dev/dri/card0", O_RDWR | O_CLOEXEC);
  if (real_gpu < 0) {
    GTEST_SKIP() << "no real DRM device available to inherit";
  }

  const pid_t child = fork();
  ASSERT_GE(child, 0) << "fork failed: " << std::strerror(errno);
  if (child == 0) {
    alarm(10);
    // Clearing FD_CLOEXEC is the no-duplication laundering route.
    if (!(fcntl(real_gpu, F_SETFD, 0) < 0 && errno == ENODEV)) {
      _exit(60);
    }
    // Setting it is harmless and must still be permitted.
    if (fcntl(real_gpu, F_SETFD, FD_CLOEXEC) != 0) {
      _exit(61);
    }
    // Ordinary queries must keep working.
    if (fcntl(real_gpu, F_GETFD) < 0) {
      _exit(62);
    }
    _exit(0);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0)
      << "60=F_SETFD cleared FD_CLOEXEC on a real GPU fd, 61=setting FD_CLOEXEC was "
      << "wrongly refused, 62=an ordinary fcntl query was wrongly refused";
  EXPECT_EQ(close(real_gpu), 0);
}

// dup3 is gated on the same path as dup2 but is worth its own case: it takes an
// explicit flags argument, so the laundering shape (flags without O_CLOEXEC) is
// expressed differently, and a future refactor could plausibly gate one and not the
// other. Both flag forms must be refused on a real GPU fd -- a child has no business
// operating real hardware whether or not the copy would survive exec -- while dup3
// on an ordinary descriptor must keep working.
TEST(InterposerForkTest, ChildRefusesDup3OnInheritedGpuFd) {
  int real_gpu = ::open("/dev/dri/card0", O_RDWR | O_CLOEXEC);
  if (real_gpu < 0) {
    GTEST_SKIP() << "no real DRM device available to inherit";
  }
  int ordinary = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
  ASSERT_GE(ordinary, 0);

  const pid_t child = fork();
  ASSERT_GE(child, 0) << "fork failed: " << std::strerror(errno);
  if (child == 0) {
    alarm(10);
    // Without O_CLOEXEC the copy would survive exec -- the laundering route.
    if (!(dup3(real_gpu, 220, 0) < 0 && errno == ENODEV)) {
      _exit(90);
    }
    // With O_CLOEXEC it would not survive exec, but the child still must not get a
    // usable real-hardware descriptor.
    if (!(dup3(real_gpu, 221, O_CLOEXEC) < 0 && errno == ENODEV)) {
      _exit(91);
    }
    // Ordinary descriptors are unaffected.
    if (dup3(ordinary, 222, O_CLOEXEC) < 0) {
      _exit(92);
    }
    _exit(0);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0)
      << "90=dup3 laundered a real GPU fd, 91=dup3 with O_CLOEXEC still handed one "
      << "over, 92=dup3 on an ordinary fd was wrongly refused";
  EXPECT_EQ(close(ordinary), 0);
  EXPECT_EQ(close(real_gpu), 0);
}

// mmap64 is a distinct exported symbol, and _FILE_OFFSET_BITS=64 redirects even a
// source-level mmap() call to it. Exporting only mmap would let those calls bypass
// the child refusal and all emulator routing, exactly as would have happened for
// fcntl64. Call it explicitly so the test cannot be silently re-bound.
extern "C" void *mmap64(void *, size_t, int, int, int, __off64_t);

TEST(InterposerForkTest, ChildRefusesMmap64OnInheritedGpuFd) {
  int real_gpu = ::open("/dev/dri/card0", O_RDWR | O_CLOEXEC);
  if (real_gpu < 0) {
    GTEST_SKIP() << "no real DRM device available to inherit";
  }

  const pid_t child = fork();
  ASSERT_GE(child, 0) << "fork failed: " << std::strerror(errno);
  if (child == 0) {
    alarm(10);
    void *p = mmap64(nullptr, 4096, PROT_READ, MAP_SHARED, real_gpu, 0);
    if (!(p == MAP_FAILED && errno == ENODEV)) {
      _exit(70);
    }
    _exit(0);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0) << "70=mmap64 bypassed the child GPU-fd refusal";
  EXPECT_EQ(close(real_gpu), 0);
}

// The child's fopen must keep libc's own mode parser. An earlier version re-derived
// open flags and used fdopen, which silently lost the 0666 creation mode for "w"/"a"
// (files came out mode 0000) and the "x" exclusive modifier (truncating instead of
// failing EEXIST).
void check_child_fopen_modes() {
  rocjitsu::test::ScopedTempDirectory tmp;
  ASSERT_TRUE(tmp.initialize("rj_fopen_"));
  const std::string target = tmp.path() + "/created";

  const pid_t child = fork();
  ASSERT_GE(child, 0) << "fork failed: " << std::strerror(errno);
  if (child == 0) {
    alarm(10);
    // Pin the umask so the expected mode is exact. Without this the assertion has to
    // weaken to "some bit is set", which would accept genuinely wrong modes -- and
    // would wrongly fail under an ambient umask of 0777, where 0000 is correct.
    ::umask(0);

    FILE *w = fopen(target.c_str(), "w");
    if (!w) {
      _exit(80);
    }
    fclose(w);
    struct stat st {};
    if (::stat(target.c_str(), &st) != 0) {
      _exit(81);
    }
    if ((st.st_mode & 07777) != 0666) {
      _exit(82); // must be exactly 0666 & ~umask(0); mode 0000 was the old bug.
    }

    // Seed content so "wx" failing is distinguishable from "wx" truncating and then
    // failing -- a null return alone does not prove the file was left alone.
    FILE *seed = fopen(target.c_str(), "w");
    if (!seed) {
      _exit(83);
    }
    fputs("SENTINEL", seed);
    fclose(seed);

    errno = 0;
    FILE *excl = fopen(target.c_str(), "wx");
    const int excl_errno = errno;
    if (excl != nullptr) {
      fclose(excl);
      _exit(84); // "x" must refuse an existing file.
    }
    if (excl_errno != EEXIST) {
      _exit(85);
    }
    char buf[32] = {};
    FILE *rd = fopen(target.c_str(), "r");
    if (!rd) {
      _exit(86);
    }
    const char *got = fgets(buf, sizeof(buf), rd);
    fclose(rd);
    if (!got || std::strcmp(buf, "SENTINEL") != 0) {
      _exit(87); // truncated despite failing: the destructive-then-fail shape.
    }
    _exit(0);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0)
      << "80/81=fopen(\"w\") failed, 82=creation mode was not 0666 under umask(0), "
      << "83=seeding failed, 84=\"wx\" opened an existing file, 85=wrong errno, "
      << "86/87=\"wx\" truncated the file before failing";
}

TEST(InterposerFreshForkTest, ChildFopenPreservesLibcModeSemantics) { check_child_fopen_modes(); }

TEST(InterposerForkTest, ChildFopenPreservesLibcModeSemantics) {
  const int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  check_child_fopen_modes();
  EXPECT_EQ(close(kfd), 0);
}

// Names lie; device identity does not. A symlink can point at the real KFD under any
// name, a chain can hide it another level down, and an unrelated node can be *named*
// like KFD without being one. The child classifier resolves the target and compares
// st_rdev against the host KFD recorded at init, so all three must come out right --
// including the reverse case, which a substring check would wrongly refuse.
TEST(InterposerForkTest, ChildClassifiesGpuEndpointsByIdentityNotName) {
  struct stat kfd_st {};
  if (::stat("/dev/kfd", &kfd_st) != 0 || !S_ISCHR(kfd_st.st_mode)) {
    GTEST_SKIP() << "host has no real /dev/kfd to alias";
  }

  rocjitsu::test::ScopedTempDirectory tmp;
  ASSERT_TRUE(tmp.initialize("rj_alias_"));
  const std::string aliased = tmp.path() + "/gpu";          // -> /dev/kfd
  const std::string chained = tmp.path() + "/chained";      // -> gpu -> /dev/kfd
  const std::string lookalike = tmp.path() + "/kfd_shaped"; // -> /dev/null
  ASSERT_EQ(symlink("/dev/kfd", aliased.c_str()), 0);
  ASSERT_EQ(symlink("gpu", chained.c_str()), 0);
  ASSERT_EQ(symlink("/dev/null", lookalike.c_str()), 0);

  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));

  const pid_t child = fork();
  ASSERT_GE(child, 0) << "fork failed: " << std::strerror(errno);
  if (child == 0) {
    alarm(10);
    auto refused = [](const std::string &p) {
      int fd = open(p.c_str(), O_RDWR | O_CLOEXEC);
      if (fd >= 0) {
        close(fd);
        return false;
      }
      return errno == ENODEV;
    };
    if (!refused(aliased)) {
      _exit(30); // differently named alias leaked real hardware.
    }
    if (!refused(chained)) {
      _exit(31); // chained alias leaked real hardware.
    }
    int ok = open(lookalike.c_str(), O_RDONLY | O_CLOEXEC);
    if (ok < 0) {
      _exit(32); // a node merely NAMED like KFD must not be refused.
    }
    close(ok);
    _exit(0);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0)
      << "30=named alias leaked, 31=chained alias leaked, 32=false positive on a "
      << "non-GPU node whose name resembles KFD";
  EXPECT_EQ(close(kfd), 0);
}

// The case that used to deadlock: fork racing threads that are inside interposed
// calls. Under the PID gate the child touches nothing inherited, so it must always
// reach exec. The alarm in the child is the liveness assertion.
TEST(InterposerForkTest, MultithreadedForkExecAlwaysReachesExec) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));

  std::atomic<bool> stop{false};
  std::vector<std::thread> churn;
  for (int i = 0; i < 4; ++i) {
    churn.emplace_back([&] {
      while (!stop.load(std::memory_order_acquire)) {
        int d = dup(kfd);
        if (d >= 0) {
          close(d);
        }
      }
    });
  }
  for (int i = 0; i < 2; ++i) {
    churn.emplace_back([&] {
      while (!stop.load(std::memory_order_acquire)) {
        struct stat st {};
        stat("/sys/class/kfd/kfd/topology/nodes/0/properties", &st);
      }
    });
  }

  for (int round = 0; round < 24; ++round) {
    const pid_t child = fork();
    ASSERT_GE(child, 0) << "fork failed: " << std::strerror(errno);
    if (child == 0) {
      alarm(10);
      execl("/bin/true", "true", static_cast<char *>(nullptr));
      _exit(127); // exec failed
    }
    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status))
        << "round " << round << ": child never reached exec (a fork racing an "
        << "interposed call must not be able to block on inherited state)";
    EXPECT_EQ(WEXITSTATUS(status), 0) << "round " << round;
  }

  stop.store(true, std::memory_order_release);
  for (auto &t : churn) {
    t.join();
  }
  EXPECT_EQ(close(kfd), 0);
}

// system() and popen() fork internally without going through our exported fork(),
// so they exercise the same child path via a route we do not control.
TEST(InterposerForkTest, SystemAndPopenWorkFromAMultithreadedParent) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));

  std::atomic<bool> stop{false};
  std::vector<std::thread> churn;
  for (int i = 0; i < 4; ++i) {
    churn.emplace_back([&] {
      while (!stop.load(std::memory_order_acquire)) {
        int d = dup(kfd);
        if (d >= 0) {
          close(d);
        }
      }
    });
  }

  for (int round = 0; round < 8; ++round) {
    EXPECT_EQ(system("/bin/true"), 0) << "round " << round;
    FILE *pipe = popen("/bin/echo rocjitsu", "r");
    ASSERT_NE(pipe, nullptr) << "round " << round;
    char buf[64] = {};
    EXPECT_NE(fgets(buf, sizeof(buf), pipe), nullptr);
    EXPECT_STREQ(buf, "rocjitsu\n");
    EXPECT_EQ(pclose(pipe), 0) << "round " << round;
  }

  stop.store(true, std::memory_order_release);
  for (auto &t : churn) {
    t.join();
  }
  EXPECT_EQ(close(kfd), 0);
}

// posix_spawn uses vfork/CLONE_VFORK internally, where the child shares the parent's
// address space until exec. The gate must not mutate anything in that window.
TEST(InterposerForkTest, PosixSpawnFromAMultithreadedParent) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));

  std::atomic<bool> stop{false};
  std::vector<std::thread> churn;
  for (int i = 0; i < 4; ++i) {
    churn.emplace_back([&] {
      while (!stop.load(std::memory_order_acquire)) {
        int d = dup(kfd);
        if (d >= 0) {
          close(d);
        }
      }
    });
  }

  for (int round = 0; round < 8; ++round) {
    pid_t spawned = -1;
    char prog[] = "/bin/true";
    char *const argv[] = {prog, nullptr};
    ASSERT_EQ(posix_spawn(&spawned, prog, nullptr, nullptr, argv, environ), 0) << "round " << round;
    int status = 0;
    ASSERT_EQ(waitpid(spawned, &status, 0), spawned);
    EXPECT_TRUE(WIFEXITED(status)) << "round " << round;
    EXPECT_EQ(WEXITSTATUS(status), 0) << "round " << round;
  }

  stop.store(true, std::memory_order_release);
  for (auto &t : churn) {
    t.join();
  }
  // The parent's own KFD routing must be untouched by all that spawning.
  EXPECT_TRUE(kfd_version_ok(kfd));
  EXPECT_EQ(close(kfd), 0);
}

// RETIRED: this exercised fork-WITHOUT-exec after the parent started a local GPU
// backend. The child re-opened KFD/DRM and ran GEM + syncobj work. That contradicts the
// contract local mode can actually honour (see InterposerForkTest above): the
// simulator lives in this address space and its driver locks cannot be drained by an
// atfork handler. The capability is only supportable where the state is NOT in the
// forking address space, i.e. daemon mode -- and re-homing it there needs its own
// design first, because a daemon-mode child still inherits the client-side context,
// RemoteDriver, fd maps and shared_ptr control blocks. Being out-of-process removes
// the simulator from the child, not the proxy. Tracked separately; do not simply
// move this test.

TEST(InterposerSyncobjTest, ConcurrentVmUpdatesShareTimeline) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int drm = open_drm_render();
  if (drm < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }

  drm_syncobj_create create{};
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_CREATE, &create), 0);
  constexpr size_t kBoSize = 0x1000;
  const std::array<uint64_t, 2> vas = {0x1000000000ULL, 0x1000100000ULL};
  std::array<int, 2> dmabufs = {make_sized_memfd(kBoSize), make_sized_memfd(kBoSize)};
  ASSERT_GE(dmabufs[0], 0);
  ASSERT_GE(dmabufs[1], 0);
  std::array<uint32_t, 2> gem_handles{};
  ASSERT_TRUE(prime_import(drm, dmabufs[0], &gem_handles[0]));
  ASSERT_TRUE(prime_import(drm, dmabufs[1], &gem_handles[1]));

  const unsigned long gem_va = DRM_AMDGPU_GEM_VA_request();
  std::atomic<uint64_t> next_point{0};
  std::array<int, 2> results = {-1, -1};
  std::barrier start(3);
  auto submit = [&](size_t index) {
    drm_amdgpu_gem_va map{};
    map.handle = gem_handles[index];
    map.operation = AMDGPU_VA_OP_MAP;
    map.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
    map.va_address = vas[index];
    map.map_size = kBoSize;
    map.vm_timeline_point = next_point.fetch_add(1) + 1;
    map.vm_timeline_syncobj_out = create.handle;
    start.arrive_and_wait();
    results[index] = ioctl(drm, gem_va, &map);
  };
  std::thread first(submit, 0);
  std::thread second(submit, 1);
  start.arrive_and_wait();
  first.join();
  second.join();
  EXPECT_EQ(results[0], 0);
  EXPECT_EQ(results[1], 0);

  uint32_t handles[] = {create.handle};
  uint64_t points[] = {2};
  drm_syncobj_timeline_wait wait{};
  wait.handles = reinterpret_cast<uintptr_t>(handles);
  wait.points = reinterpret_cast<uintptr_t>(points);
  wait.count_handles = 1;
  wait.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), 0);

  for (size_t i = 0; i < gem_handles.size(); ++i) {
    drm_amdgpu_gem_va unmap{};
    unmap.handle = gem_handles[i];
    unmap.operation = AMDGPU_VA_OP_UNMAP;
    unmap.va_address = vas[i];
    unmap.map_size = kBoSize;
    EXPECT_EQ(ioctl(drm, gem_va, &unmap), 0);
    EXPECT_EQ(gem_close(drm, gem_handles[i]), 0);
    EXPECT_EQ(close(dmabufs[i]), 0);
  }
  drm_syncobj_destroy destroy{};
  destroy.handle = create.handle;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerSyncobjTest, OutOfOrderTimelinePointPreservesWatermark) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int drm = open_drm_render();
  if (drm < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }

  drm_syncobj_create create{};
  ASSERT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_CREATE, &create), 0);
  constexpr size_t kBoSize = 0x1000;
  constexpr uint64_t kVa = 0x1000000000ULL;
  int dmabuf = make_sized_memfd(kBoSize);
  ASSERT_GE(dmabuf, 0);
  uint32_t gem_handle = 0;
  ASSERT_TRUE(prime_import(drm, dmabuf, &gem_handle));

  const unsigned long gem_va = DRM_AMDGPU_GEM_VA_request();
  drm_amdgpu_gem_va map{};
  map.handle = gem_handle;
  map.operation = AMDGPU_VA_OP_MAP;
  map.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  map.va_address = kVa;
  map.map_size = kBoSize;
  map.vm_timeline_point = 2;
  map.vm_timeline_syncobj_out = create.handle;
  ASSERT_EQ(ioctl(drm, gem_va, &map), 0);

  drm_amdgpu_gem_va unmap{};
  unmap.handle = gem_handle;
  unmap.operation = AMDGPU_VA_OP_UNMAP;
  unmap.va_address = kVa;
  unmap.map_size = kBoSize;
  unmap.vm_timeline_point = 1;
  unmap.vm_timeline_syncobj_out = create.handle;
  EXPECT_EQ(ioctl(drm, gem_va, &unmap), 0);

  uint32_t handles[] = {create.handle};
  uint64_t points[] = {2};
  drm_syncobj_timeline_wait wait{};
  wait.handles = reinterpret_cast<uintptr_t>(handles);
  wait.points = reinterpret_cast<uintptr_t>(points);
  wait.count_handles = 1;
  wait.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wait), 0);

  drm_syncobj_destroy destroy{};
  destroy.handle = create.handle;
  EXPECT_EQ(ioctl(drm, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy), 0);
  EXPECT_EQ(gem_close(drm, gem_handle), 0);
  EXPECT_EQ(close(dmabuf), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerGemTest, GemNamespaceIsPrivateButSharedByDuplicates) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int owner = open_drm_render();
  int foreign = open_drm_render();
  if (owner < 0 || foreign < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }
  int owner_dup = dup(owner);
  ASSERT_GE(owner_dup, 0);

  constexpr size_t kBoSize = 0x1000;
  constexpr uint64_t kVa = 0x1000000000ULL;
  int dmabuf = make_sized_memfd(kBoSize);
  ASSERT_GE(dmabuf, 0);
  uint32_t gem_handle = 0;
  ASSERT_TRUE(prime_import(owner, dmabuf, &gem_handle));

  const unsigned long gem_va = DRM_AMDGPU_GEM_VA_request();
  drm_amdgpu_gem_va update{};
  update.handle = gem_handle;
  update.operation = AMDGPU_VA_OP_MAP;
  update.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  update.va_address = kVa;
  update.map_size = kBoSize;

  EXPECT_EQ(ioctl(foreign, gem_va, &update), -1);
  EXPECT_EQ(errno, ENOENT);
  update.operation = AMDGPU_VA_OP_REPLACE;
  EXPECT_EQ(ioctl(foreign, gem_va, &update), -1);
  EXPECT_EQ(errno, ENOENT);

  // A duplicate resolves to the same DRM file and can use the imported handle.
  update.operation = AMDGPU_VA_OP_MAP;
  ASSERT_EQ(ioctl(owner_dup, gem_va, &update), 0);

  update.operation = AMDGPU_VA_OP_UNMAP;
  EXPECT_EQ(ioctl(foreign, gem_va, &update), -1);
  EXPECT_EQ(errno, ENOENT);
  ASSERT_EQ(ioctl(owner, gem_va, &update), 0);

  update.operation = AMDGPU_VA_OP_MAP;
  ASSERT_EQ(ioctl(owner, gem_va, &update), 0);
  drm_amdgpu_gem_va clear{};
  clear.operation = AMDGPU_VA_OP_CLEAR;
  clear.va_address = kVa;
  clear.map_size = kBoSize;
  EXPECT_EQ(ioctl(foreign, gem_va, &clear), -1);
  EXPECT_EQ(errno, EINVAL);
  update.operation = AMDGPU_VA_OP_UNMAP;
  ASSERT_EQ(ioctl(owner, gem_va, &update), 0)
      << "a foreign CLEAR must not remove the owner's mapping";

  update.operation = AMDGPU_VA_OP_MAP;
  ASSERT_EQ(ioctl(owner, gem_va, &update), 0);
  EXPECT_EQ(gem_close(foreign, gem_handle), -1);
  EXPECT_EQ(errno, ENOENT);
  update.operation = AMDGPU_VA_OP_UNMAP;
  ASSERT_EQ(ioctl(owner, gem_va, &update), 0)
      << "a foreign GEM_CLOSE must not destroy the owner's handle";

  EXPECT_EQ(gem_close(owner_dup, gem_handle), 0);
  EXPECT_EQ(close(dmabuf), 0);
  EXPECT_EQ(close(owner_dup), 0);
  EXPECT_EQ(close(foreign), 0);
  EXPECT_EQ(close(owner), 0);
  EXPECT_EQ(close(kfd), 0);
}

TEST(InterposerGemTest, SparseReservationsPreserveRangesAndFileOwnership) {
  const int drm = open_drm_render();
  ASSERT_GE(drm, 0);
  const int alias = dup(drm);
  const int foreign = open_drm_render();
  ASSERT_GE(alias, 0);
  ASSERT_GE(foreign, 0);
  constexpr uint64_t base = 0x2000000000ull;
  const auto request = DRM_AMDGPU_GEM_VA_request();
  drm_amdgpu_gem_va sparse{};
  sparse.operation = AMDGPU_VA_OP_MAP;
  sparse.flags = AMDGPU_VM_PAGE_PRT;
  sparse.va_address = base;
  sparse.map_size = 1ull << 36; // A VA reservation must not allocate resident storage.
  ASSERT_EQ(ioctl(drm, request, &sparse), 0);
  EXPECT_EQ(ioctl(alias, request, &sparse), -1);
  EXPECT_EQ(errno, EINVAL);
  sparse.operation = AMDGPU_VA_OP_REPLACE;
  EXPECT_EQ(ioctl(foreign, request, &sparse), -1);
  EXPECT_EQ(errno, EINVAL);

  // Clear a page in the middle; neither remaining tail becomes available.
  drm_amdgpu_gem_va clear{};
  clear.operation = AMDGPU_VA_OP_CLEAR;
  clear.va_address = base + 4096;
  clear.map_size = 1;
  EXPECT_EQ(ioctl(alias, request, &clear), -1);
  EXPECT_EQ(errno, EINVAL);
  clear.va_address += 1;
  clear.map_size = 4096;
  EXPECT_EQ(ioctl(alias, request, &clear), -1);
  EXPECT_EQ(errno, EINVAL);
  // Rejected updates must preserve the original reservation as one exact range.
  sparse.operation = AMDGPU_VA_OP_UNMAP;
  ASSERT_EQ(ioctl(alias, request, &sparse), 0);
  sparse.operation = AMDGPU_VA_OP_MAP;
  ASSERT_EQ(ioctl(alias, request, &sparse), 0);
  clear.va_address = base + 4096;
  ASSERT_EQ(ioctl(alias, request, &clear), 0);
  sparse.operation = AMDGPU_VA_OP_MAP;
  sparse.map_size = 4096;
  for (uint64_t offset : {0ull, 8192ull}) {
    sparse.va_address = base + offset;
    EXPECT_EQ(ioctl(drm, request, &sparse), -1);
    EXPECT_EQ(errno, EINVAL);
  }
  sparse.va_address = base + 4096;
  ASSERT_EQ(ioctl(drm, request, &sparse), 0);
  sparse.operation = AMDGPU_VA_OP_UNMAP;
  ASSERT_EQ(ioctl(alias, request, &sparse), 0);
  sparse.operation = AMDGPU_VA_OP_MAP;
  sparse.map_size = 0;
  EXPECT_EQ(ioctl(drm, request, &sparse), -1);
  EXPECT_EQ(errno, EINVAL);
  sparse.map_size = 4096;
  sparse.va_address = UINT64_MAX - 4095;
  EXPECT_EQ(ioctl(drm, request, &sparse), -1);
  EXPECT_EQ(errno, EINVAL);

  // Reservations survive duplicate close, but not the last close of their file.
  ASSERT_EQ(close(drm), 0);
  sparse.va_address = base;
  EXPECT_EQ(ioctl(foreign, request, &sparse), -1);
  ASSERT_EQ(close(alias), 0);
  ASSERT_EQ(ioctl(foreign, request, &sparse), 0);
  EXPECT_EQ(close(foreign), 0);
}

TEST(InterposerGemTest, IndependentDrmFilesRejectOverlappingMappings) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int first_drm = open_drm_render();
  int second_drm = open_drm_render();
  if (first_drm < 0 || second_drm < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }

  constexpr size_t kBoSize = 0x1000;
  constexpr uint64_t kVa = 0x1000000000ULL;
  int first_dmabuf = make_sized_memfd(kBoSize);
  int second_dmabuf = make_sized_memfd(kBoSize);
  ASSERT_GE(first_dmabuf, 0);
  ASSERT_GE(second_dmabuf, 0);
  uint32_t first_handle = 0;
  uint32_t second_handle = 0;
  ASSERT_TRUE(prime_import(first_drm, first_dmabuf, &first_handle));
  ASSERT_TRUE(prime_import(second_drm, second_dmabuf, &second_handle));

  const unsigned long gem_va = DRM_AMDGPU_GEM_VA_request();
  drm_amdgpu_gem_va first_map{};
  first_map.handle = first_handle;
  first_map.operation = AMDGPU_VA_OP_MAP;
  first_map.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  first_map.va_address = kVa;
  first_map.map_size = kBoSize;
  ASSERT_EQ(ioctl(first_drm, gem_va, &first_map), 0);

  drm_amdgpu_gem_va second_map = first_map;
  second_map.handle = second_handle;
  EXPECT_EQ(ioctl(second_drm, gem_va, &second_map), -1);
  EXPECT_EQ(errno, EINVAL);
  second_map.operation = AMDGPU_VA_OP_REPLACE;
  EXPECT_EQ(ioctl(second_drm, gem_va, &second_map), -1);
  EXPECT_EQ(errno, EINVAL);

  drm_amdgpu_gem_va first_unmap = first_map;
  first_unmap.operation = AMDGPU_VA_OP_UNMAP;
  first_unmap.flags = 0;
  ASSERT_EQ(ioctl(first_drm, gem_va, &first_unmap), 0)
      << "rejected foreign updates must leave the first mapping intact";

  // Once the first file releases the shared VA, the second file may claim it.
  second_map.operation = AMDGPU_VA_OP_MAP;
  ASSERT_EQ(ioctl(second_drm, gem_va, &second_map), 0);
  drm_amdgpu_gem_va second_unmap = second_map;
  second_unmap.operation = AMDGPU_VA_OP_UNMAP;
  second_unmap.flags = 0;
  EXPECT_EQ(ioctl(second_drm, gem_va, &second_unmap), 0);

  EXPECT_EQ(gem_close(second_drm, second_handle), 0);
  EXPECT_EQ(gem_close(first_drm, first_handle), 0);
  EXPECT_EQ(close(second_dmabuf), 0);
  EXPECT_EQ(close(first_dmabuf), 0);
  EXPECT_EQ(close(second_drm), 0);
  EXPECT_EQ(close(first_drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

// A dmabuf export fd number that is closed and then recycled by a second export
// must resolve to a DISTINCT, stable GEM handle — never one derived from the fd
// number. Two concurrently-live BOs whose export fds happened to reuse the same
// integer must keep independent handles and independent GPU mappings, and closing
// one handle must not disturb the other. This pins the fix for the old
// handle = dmabuf_fd + 1 scheme, under which a recycled fd tore down a live BO.
TEST(InterposerGemTest, ReusedDmabufFdMintsDistinctHandles) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));

  int drm = open_drm_render();
  if (drm < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }

  constexpr size_t kBoSize = 0x1000;
  const unsigned long gem_va = DRM_AMDGPU_GEM_VA_request();
  const uint64_t va_a = 0x1000000000ULL;
  const uint64_t va_b = 0x1000100000ULL;

  // First BO: import and map it (the export fd must stay open across MAP, which
  // lazily mmaps the backing pages — mirrors ROCr, which closes the export fd only
  // AFTER access setup). Then close the export fd so its number becomes free.
  int dmabuf_a = make_sized_memfd(kBoSize);
  ASSERT_GE(dmabuf_a, 0);
  uint32_t handle_a = 0;
  ASSERT_TRUE(prime_import(drm, dmabuf_a, &handle_a));
  ASSERT_NE(handle_a, 0u);

  drm_amdgpu_gem_va map_a{};
  map_a.handle = handle_a;
  map_a.operation = AMDGPU_VA_OP_MAP;
  map_a.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  map_a.va_address = va_a;
  map_a.map_size = kBoSize;
  ASSERT_EQ(ioctl(drm, gem_va, &map_a), 0);

  const int reused_number = dmabuf_a;
  ASSERT_EQ(close(dmabuf_a), 0); // A's mapping stays live; the handle owns it now.

  // Second BO: force a fresh memfd onto the SAME fd number A's export used, then
  // import + map it. Under the old handle = dmabuf_fd + 1 scheme this PRIME would
  // collide with A's still-live handle and tear down A's BO; with stable handles it
  // must mint a distinct handle and leave A untouched.
  int tmp = make_sized_memfd(kBoSize);
  ASSERT_GE(tmp, 0);
  int dmabuf_b = reused_number;
  // If make_sized_memfd already recycled the freed number for `tmp`, it is already
  // the reused number — dup2 onto itself then close would leave it closed, so just
  // use it directly. Otherwise move it onto the reused number.
  if (tmp != dmabuf_b) {
    ASSERT_EQ(dup2(tmp, dmabuf_b), dmabuf_b);
    ASSERT_EQ(close(tmp), 0);
  }
  uint32_t handle_b = 0;
  ASSERT_TRUE(prime_import(drm, dmabuf_b, &handle_b));
  ASSERT_NE(handle_b, 0u);
  EXPECT_NE(handle_a, handle_b)
      << "a recycled dmabuf fd number must not collide with a live handle";

  drm_amdgpu_gem_va map_b{};
  map_b.handle = handle_b;
  map_b.operation = AMDGPU_VA_OP_MAP;
  map_b.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  map_b.va_address = va_b;
  map_b.map_size = kBoSize;
  ASSERT_EQ(ioctl(drm, gem_va, &map_b), 0);
  close(dmabuf_b); // B's mapping stays live via its handle.

  // A must still be fully live despite B reusing its export fd number: A's own
  // UNMAP through A's handle must still succeed (proving B's PRIME did not tear
  // down A's mapping).
  drm_amdgpu_gem_va unmap_a{};
  unmap_a.handle = handle_a;
  unmap_a.operation = AMDGPU_VA_OP_UNMAP;
  unmap_a.va_address = va_a;
  unmap_a.map_size = kBoSize;
  EXPECT_EQ(ioctl(drm, gem_va, &unmap_a), 0)
      << "reusing A's export fd number for B must not tear down A's mapping";

  // Closing A's handle must not disturb B: B's UNMAP through its own handle must
  // still succeed afterward.
  EXPECT_EQ(gem_close(drm, handle_a), 0);
  drm_amdgpu_gem_va unmap_b{};
  unmap_b.handle = handle_b;
  unmap_b.operation = AMDGPU_VA_OP_UNMAP;
  unmap_b.va_address = va_b;
  unmap_b.map_size = kBoSize;
  EXPECT_EQ(ioctl(drm, gem_va, &unmap_b), 0)
      << "closing the recycled-fd sibling handle must not tear down this BO's mapping";

  EXPECT_EQ(gem_close(drm, handle_b), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

// UNMAP with a handle that does not own the exact range must fail rather than
// tear down another handle's PTEs or report a phantom success.
TEST(InterposerGemTest, UnmapWithWrongHandleFails) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int drm = open_drm_render();
  if (drm < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }

  constexpr size_t kBoSize = 0x1000;
  int dmabuf_a = make_sized_memfd(kBoSize);
  ASSERT_GE(dmabuf_a, 0);
  int dmabuf_b = make_sized_memfd(kBoSize);
  ASSERT_GE(dmabuf_b, 0);
  uint32_t handle_a = 0, handle_b = 0;
  ASSERT_TRUE(prime_import(drm, dmabuf_a, &handle_a));
  ASSERT_TRUE(prime_import(drm, dmabuf_b, &handle_b));

  const unsigned long gem_va = DRM_AMDGPU_GEM_VA_request();
  const uint64_t va_a = 0x1000000000ULL;
  drm_amdgpu_gem_va map_a{};
  map_a.handle = handle_a;
  map_a.operation = AMDGPU_VA_OP_MAP;
  map_a.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  map_a.va_address = va_a;
  map_a.map_size = kBoSize;
  ASSERT_EQ(ioctl(drm, gem_va, &map_a), 0);

  // UNMAP of A's range through B's handle must fail (B does not own it) and leave
  // A's mapping intact, so A's own UNMAP then succeeds.
  drm_amdgpu_gem_va bad_unmap{};
  bad_unmap.handle = handle_b;
  bad_unmap.operation = AMDGPU_VA_OP_UNMAP;
  bad_unmap.va_address = va_a;
  bad_unmap.map_size = kBoSize;
  EXPECT_EQ(ioctl(drm, gem_va, &bad_unmap), -1);

  drm_amdgpu_gem_va good_unmap{};
  good_unmap.handle = handle_a;
  good_unmap.operation = AMDGPU_VA_OP_UNMAP;
  good_unmap.va_address = va_a;
  good_unmap.map_size = kBoSize;
  EXPECT_EQ(ioctl(drm, gem_va, &good_unmap), 0)
      << "A's mapping must survive a wrong-handle UNMAP attempt";

  EXPECT_EQ(gem_close(drm, handle_a), 0);
  EXPECT_EQ(gem_close(drm, handle_b), 0);
  EXPECT_EQ(close(dmabuf_a), 0);
  EXPECT_EQ(close(dmabuf_b), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

// PRIME_FD_TO_HANDLE dups the export fd internally, so the caller may close its
// export fd BEFORE GEM_VA MAP and the deferred lazy backing mmap must still succeed
// (the handle owns a private dup of the dmabuf that outlives the caller's fd).
TEST(InterposerGemTest, MapSucceedsAfterExportFdClosed) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int drm = open_drm_render();
  if (drm < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }

  constexpr size_t kBoSize = 0x1000;
  int dmabuf = make_sized_memfd(kBoSize);
  ASSERT_GE(dmabuf, 0);
  uint32_t handle = 0;
  ASSERT_TRUE(prime_import(drm, dmabuf, &handle));
  ASSERT_NE(handle, 0u);

  // Close the export fd BEFORE mapping. Under the old scheme (store the raw fd for a
  // later lazy mmap) this would either fail or map an unrelated recycled fd. Force a
  // recycle of the number so a lingering raw-fd dependency would be caught.
  const int reused_number = dmabuf;
  ASSERT_EQ(close(dmabuf), 0);
  int filler = make_sized_memfd(kBoSize);
  ASSERT_GE(filler, 0);
  if (filler != reused_number) {
    ASSERT_EQ(dup2(filler, reused_number), reused_number);
    ASSERT_EQ(close(filler), 0);
  }

  const unsigned long gem_va = DRM_AMDGPU_GEM_VA_request();
  const uint64_t va = 0x1000000000ULL;
  drm_amdgpu_gem_va map{};
  map.handle = handle;
  map.operation = AMDGPU_VA_OP_MAP;
  map.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  map.va_address = va;
  map.map_size = kBoSize;
  EXPECT_EQ(ioctl(drm, gem_va, &map), 0)
      << "GEM_VA MAP must succeed via the handle's private dmabuf dup after the "
         "caller closed (and recycled) its export fd";

  drm_amdgpu_gem_va unmap{};
  unmap.handle = handle;
  unmap.operation = AMDGPU_VA_OP_UNMAP;
  unmap.va_address = va;
  unmap.map_size = kBoSize;
  EXPECT_EQ(ioctl(drm, gem_va, &unmap), 0);
  EXPECT_EQ(gem_close(drm, handle), 0);
  EXPECT_EQ(close(reused_number), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

// AMDGPU_VA_OP_REPLACE at a VA that overlaps an existing mapping of a DIFFERENT size
// must split the old mapping, not silently install overlapping PTEs. After a REPLACE, the old
// owner's stale range must be gone: its handle's UNMAP of the original range must fail, and no
// double-unmap can occur.
TEST(InterposerGemTest, ReplaceEvictsOverlappingDifferentSizeRange) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int drm = open_drm_render();
  if (drm < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }

  constexpr size_t kBigBo = 0x4000;
  constexpr size_t kSmallBo = 0x1000;
  const unsigned long gem_va = DRM_AMDGPU_GEM_VA_request();
  const uint64_t va = 0x1000000000ULL;

  int dmabuf_a = make_sized_memfd(kBigBo);
  ASSERT_GE(dmabuf_a, 0);
  int dmabuf_b = make_sized_memfd(kSmallBo);
  ASSERT_GE(dmabuf_b, 0);
  uint32_t handle_a = 0, handle_b = 0;
  ASSERT_TRUE(prime_import(drm, dmabuf_a, &handle_a));
  ASSERT_TRUE(prime_import(drm, dmabuf_b, &handle_b));

  // A maps a large range at va.
  drm_amdgpu_gem_va map_a{};
  map_a.handle = handle_a;
  map_a.operation = AMDGPU_VA_OP_MAP;
  map_a.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  map_a.va_address = va;
  map_a.map_size = kBigBo;
  ASSERT_EQ(ioctl(drm, gem_va, &map_a), 0);

  // B REPLACEs a SMALLER range at the same base va. This overlaps A's range but is
  // not identical; it must still evict A's mapping.
  drm_amdgpu_gem_va replace_b{};
  replace_b.handle = handle_b;
  replace_b.operation = AMDGPU_VA_OP_REPLACE;
  replace_b.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  replace_b.va_address = va;
  replace_b.map_size = kSmallBo;
  EXPECT_EQ(ioctl(drm, gem_va, &replace_b), 0)
      << "REPLACE overlapping a different-size range must succeed and evict it";

  // A's original range is gone: A's UNMAP of it must now fail (the record was evicted
  // by the overlap-aware REPLACE, so A cannot double-unmap B's new PTEs).
  drm_amdgpu_gem_va unmap_a{};
  unmap_a.handle = handle_a;
  unmap_a.operation = AMDGPU_VA_OP_UNMAP;
  unmap_a.va_address = va;
  unmap_a.map_size = kBigBo;
  EXPECT_EQ(ioctl(drm, gem_va, &unmap_a), -1)
      << "A's overlapping range must have been evicted by B's REPLACE";

  // Only the replaced prefix is gone; the rest of A stays mapped.
  unmap_a.va_address = va + kSmallBo;
  unmap_a.map_size = kBigBo - kSmallBo;
  EXPECT_EQ(ioctl(drm, gem_va, &unmap_a), 0);

  // B's new range is live and its UNMAP succeeds exactly once.
  drm_amdgpu_gem_va unmap_b{};
  unmap_b.handle = handle_b;
  unmap_b.operation = AMDGPU_VA_OP_UNMAP;
  unmap_b.va_address = va;
  unmap_b.map_size = kSmallBo;
  EXPECT_EQ(ioctl(drm, gem_va, &unmap_b), 0);

  EXPECT_EQ(gem_close(drm, handle_a), 0);
  EXPECT_EQ(gem_close(drm, handle_b), 0);
  EXPECT_EQ(close(dmabuf_a), 0);
  EXPECT_EQ(close(dmabuf_b), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

// After B REPLACEs A's range, closing A must NOT tear down B's PTEs: the REPLACE
// transferred ownership of the VA to B, so A's teardown has nothing to unmap there
// and B's mapping stays live (its own UNMAP still succeeds afterward).
TEST(InterposerGemTest, ReplaceTransfersOwnershipAcrossOldOwnerClose) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int drm = open_drm_render();
  if (drm < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }

  constexpr size_t kBoSize = 0x1000;
  const unsigned long gem_va = DRM_AMDGPU_GEM_VA_request();
  const uint64_t va = 0x1000000000ULL;

  int dmabuf_a = make_sized_memfd(kBoSize);
  ASSERT_GE(dmabuf_a, 0);
  int dmabuf_b = make_sized_memfd(kBoSize);
  ASSERT_GE(dmabuf_b, 0);
  uint32_t handle_a = 0, handle_b = 0;
  ASSERT_TRUE(prime_import(drm, dmabuf_a, &handle_a));
  ASSERT_TRUE(prime_import(drm, dmabuf_b, &handle_b));

  drm_amdgpu_gem_va map_a{};
  map_a.handle = handle_a;
  map_a.operation = AMDGPU_VA_OP_MAP;
  map_a.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  map_a.va_address = va;
  map_a.map_size = kBoSize;
  ASSERT_EQ(ioctl(drm, gem_va, &map_a), 0);

  drm_amdgpu_gem_va replace_b = map_a;
  replace_b.handle = handle_b;
  replace_b.operation = AMDGPU_VA_OP_REPLACE;
  ASSERT_EQ(ioctl(drm, gem_va, &replace_b), 0);

  // Ownership of the VA transferred to B: A must no longer own the range, so A's
  // UNMAP of it fails. This is the load-bearing assertion — gem_va_unmap() reports
  // success purely on process existence, not PTE presence, so without this negative
  // check the later "B's UNMAP succeeds" alone could pass even if REPLACE had failed
  // to evict A's record (A's close would then quietly tear down the shared PTE while
  // B's bookkeeping stayed intact).
  drm_amdgpu_gem_va unmap_a{};
  unmap_a.handle = handle_a;
  unmap_a.operation = AMDGPU_VA_OP_UNMAP;
  unmap_a.va_address = va;
  unmap_a.map_size = kBoSize;
  EXPECT_EQ(ioctl(drm, gem_va, &unmap_a), -1)
      << "A must not own the range after REPLACE transferred it to B";

  // Close A entirely. Its GEM_CLOSE reap must not unmap va — B owns it now.
  EXPECT_EQ(gem_close(drm, handle_a), 0);
  EXPECT_EQ(close(dmabuf_a), 0);

  // B's mapping is still live: its UNMAP through its own handle succeeds.
  drm_amdgpu_gem_va unmap_b{};
  unmap_b.handle = handle_b;
  unmap_b.operation = AMDGPU_VA_OP_UNMAP;
  unmap_b.va_address = va;
  unmap_b.map_size = kBoSize;
  EXPECT_EQ(ioctl(drm, gem_va, &unmap_b), 0)
      << "B's mapping must survive A's close after REPLACE transferred ownership";

  EXPECT_EQ(gem_close(drm, handle_b), 0);
  EXPECT_EQ(close(dmabuf_b), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}

// AMDGPU_VA_OP_CLEAR tears down a range's PTEs and updates the owning handle's
// bookkeeping, so a later GEM_CLOSE of that handle does not double-unmap the range.
// A UNMAP of the cleared range must fail (it is gone), and GEM_CLOSE must still
// succeed cleanly.
TEST(InterposerGemTest, ClearUpdatesOwnerBookkeeping) {
  int kfd = open_kfd();
  ASSERT_GE(kfd, 0);
  ASSERT_TRUE(kfd_version_ok(kfd));
  int drm = open_drm_render();
  if (drm < 0) {
    GTEST_SKIP() << "synthetic DRM render node unavailable in this configuration";
  }

  constexpr size_t kBoSize = 0x1000;
  const unsigned long gem_va = DRM_AMDGPU_GEM_VA_request();
  const uint64_t va = 0x1000000000ULL;

  int dmabuf = make_sized_memfd(kBoSize);
  ASSERT_GE(dmabuf, 0);
  uint32_t handle = 0;
  ASSERT_TRUE(prime_import(drm, dmabuf, &handle));

  drm_amdgpu_gem_va map{};
  map.handle = handle;
  map.operation = AMDGPU_VA_OP_MAP;
  map.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  map.va_address = va;
  map.map_size = kBoSize;
  ASSERT_EQ(ioctl(drm, gem_va, &map), 0);

  // CLEAR is handle-agnostic; it uses handle 0 and tears down whatever owns the VA.
  drm_amdgpu_gem_va clear{};
  clear.handle = 0;
  clear.operation = AMDGPU_VA_OP_CLEAR;
  clear.va_address = va;
  clear.map_size = kBoSize;
  EXPECT_EQ(ioctl(drm, gem_va, &clear), 0) << "CLEAR of a mapped range must succeed";

  // The range is gone from the owner's bookkeeping: an UNMAP now fails.
  drm_amdgpu_gem_va unmap{};
  unmap.handle = handle;
  unmap.operation = AMDGPU_VA_OP_UNMAP;
  unmap.va_address = va;
  unmap.map_size = kBoSize;
  EXPECT_EQ(ioctl(drm, gem_va, &unmap), -1) << "CLEAR must have removed the range record";

  // GEM_CLOSE must not double-unmap the already-cleared range.
  EXPECT_EQ(gem_close(drm, handle), 0);
  EXPECT_EQ(close(dmabuf), 0);
  EXPECT_EQ(close(drm), 0);
  EXPECT_EQ(close(kfd), 0);
}
