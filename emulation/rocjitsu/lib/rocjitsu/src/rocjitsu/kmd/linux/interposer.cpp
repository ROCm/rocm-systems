// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file interposer.cpp
/// @brief LD_PRELOAD interposer for simulated KFD and DRM compute devices.
///
/// @details Intercepts open, close, ioctl, mmap, munmap, and filesystem access
/// to route /dev/kfd operations and sysfs topology reads through one of two
/// strategies. Normal simulation creates a VM and uses SimulatedKfd to own all
/// visible GPU discovery and queue execution. DBT guest mode uses GuestKfd to
/// append one synthetic guest GPU over either real KFD hardware or an existing
/// SimulatedKfd target. The HSA tools hook maps guest-agent API calls to that
/// execution agent and translates guest code objects before loading them. All
/// mutable state is consolidated in InterposerContext. The DRM path emulates
/// render-node discovery, GEM buffers, contexts, syncobj fences, and PM4 compute
/// submission for the Vulkan userspace driver.

#include "rocjitsu/base/rj_compiler.h"
#include "rocjitsu/config/config_common.h"
#include "rocjitsu/config/dbt_guest_config.h"
#include "rocjitsu/config/topology_provider.h"
#include "rocjitsu/kmd/linux/amdgpu_properties.h"
#include "rocjitsu/kmd/linux/guest_kfd.h"
#include "rocjitsu/kmd/linux/host_access_guard.h"
#include "rocjitsu/kmd/linux/host_mapping_lock.h"
#include "rocjitsu/kmd/linux/host_signal_wait.h"
#include "rocjitsu/kmd/linux/kfd_ioctl_utils.h"
#include "rocjitsu/kmd/linux/libc_passthrough.h"
#include "rocjitsu/kmd/linux/linux_kfd.h"
#include "rocjitsu/kmd/linux/memory_backing.h"
#include "rocjitsu/kmd/linux/remote_driver.h"
#include "rocjitsu/kmd/linux/rpc.h"
#include "rocjitsu/kmd/linux/simulated_kfd.h"
#include "rocjitsu/kmd/linux/sysfs.h"
#include "rocjitsu/vm/amdgpu/hsa_clock.h"
#include "rocjitsu/vm/plugins/execution_plugin_group.h"
#include "rocjitsu/vm/plugins/plugin_loader.h"
#include "rocjitsu/vm/rj_vm.h"
#include "rocjitsu/vm/rj_vm_impl.h"
#include "util/diagnostic.h"

RJ_DIAGNOSTIC_PUSH
RJ_DIAGNOSTIC_IGNORE_PEDANTIC
#include "uapi/linux/kfd_ioctl.h"
// Vendored kernel DRM/amdgpu UAPI (MIT). Provides the real drm_version,
// drm_amdgpu_info, drm_amdgpu_info_device, drm_amdgpu_info_vram_gtt, and
// drm_amdgpu_memory_info structs so the interposer services the amdgpu DRM
// ioctl ABI directly. These are kernel ABI, not libdrm library types, so this
// keeps the interposer independent of libdrm.
#include <uapi/linux/drm/amdgpu_drm.h>
#include <uapi/linux/drm/drm.h>
RJ_DIAGNOSTIC_POP

#include "hsa/hsa.h"
#include "util/dynamic_loader.h"
#include "util/log.h"

#include "rocjitsu/base/procmap_query.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <exception>
#include <fcntl.h>
#include <format>
#include <functional>
#include <limits>
#include <linux/futex.h>
#include <linux/memfd.h>
#include <linux/sync_file.h>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <pthread.h>
#include <semaphore.h>
#include <signal.h>
#include <span>
#include <sstream>
#include <stdexcept>
#include <stdio_ext.h>
#include <string>
#include <string_view>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/shm.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <system_error>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using rocjitsu::DeferCancellation;
using rocjitsu::DeferredSignals;

// Native calls under private owner or mapping locks still forward
// SIGSYS. The trap handler can inspect native metadata but must not
// change tracked state or reacquire a lock held by the interrupted call.
thread_local volatile sig_atomic_t locked_syscall = 0;
bool recursive_mutation() {
  if (!locked_syscall) {
    return false;
  }
  errno = EBUSY;
  return true;
}
using rocjitsu::GuestKfd;
using rocjitsu::LinuxKfd;
using rocjitsu::RemoteDriver;
using rocjitsu::SimulatedKfd;
using rocjitsu::Sysfs;
using rocjitsu::with_deferred_signals;

// Guest execution may forward to the same simulator that owns exported
// files and the published topology. The caller retains the outer driver.
static SimulatedKfd *execution_simulator(LinuxKfd *driver) {
  if (auto *guest = dynamic_cast<GuestKfd *>(driver)) {
    driver = guest->execution_driver();
  }
  return dynamic_cast<SimulatedKfd *>(driver);
}

#ifdef RJ_INTERPOSER_TEST_HOOKS
static thread_local void (*borrow_hook)(int, void *) = nullptr;
static thread_local void *borrow_arg = nullptr;
static thread_local void (*fd_hook)(int, void *) = nullptr;
static thread_local void *fd_hook_arg = nullptr;
static thread_local void (*stat_hook)(int, void *) = nullptr;
static thread_local void *stat_hook_arg = nullptr;
static thread_local void (*locked_dup_hook)(int) = nullptr;
static void test_fd_operation(int fd) {
  if (auto hook = std::exchange(fd_hook, nullptr)) {
    hook(fd, fd_hook_arg);
  }
}
#endif

namespace rocjitsu {

/// @brief BO state every handle to one backing file shares.
/// @details The kernel returns the same BO for every import of its dmabuf, so
/// create info, placement, and UMD metadata set through one handle are what
/// every other handle reads.
struct GemObject {
  dev_t device = 0; ///< Backing file identity; zero when fstat failed.
  ino_t inode = 0;
  // GET_GEM_CREATE_INFO returns this record: the allocated size and the
  // GEM_CREATE alignment, domains, and flags. SET_PLACEMENT updates domains.
  drm_amdgpu_gem_create_in create_info{};
  // Userspace (libdrm amdgpu_bo_query_info / amdgpu_bo_set_metadata) reads and
  // writes this on every VMM import. An empty record is a valid buffer.
  uint64_t metadata_flags = 0;
  uint64_t tiling_info = 0;
  uint32_t metadata_size = 0;
  uint32_t metadata[64] = {};
  // The KFD allocation flags the GPU PTE type derives from, recorded at the first
  // export or import of the buffer. A duplicate of the export fd, or a repeated
  // import, has no EXPORT_DMABUF record of its own and takes them from here.
  uint32_t alloc_flags = 0;
  bool has_alloc_flags = false;
  int prime_access_mode = -1; ///< Public dma-buf mode fixed by the first export/import.
};

} // namespace rocjitsu

using rocjitsu::GemObject;

namespace {

#ifdef F_DUPFD_QUERY
constexpr int kDupfdQuery = F_DUPFD_QUERY;
#else
constexpr int kDupfdQuery = 1027; // Linux UAPI value for older libc headers.
#endif

using rocjitsu::file_identity;
using rocjitsu::FileIdentity;

constexpr int kLocalVmClosePending = INT_MAX;

static_assert(std::atomic<bool>::is_always_lock_free,
              "fork child initialization requires a lock-free backend flag");

static_assert(std::atomic<uint32_t>::is_always_lock_free,
              "futex-backed state requires a lock-free uint32_t atomic");

/// @brief Classify real GPU device identities without locks or context access.
[[nodiscard]] bool is_real_gpu_device(const struct stat &info, dev_t host_kfd) {
  constexpr unsigned kDrmMajor = 226;
  return S_ISCHR(info.st_mode) &&
         (major(info.st_rdev) == kDrmMajor || (host_kfd != 0 && info.st_rdev == host_kfd));
}

/// @brief Sleep while @p word still equals @p expected, until @p deadline or a signal.
long futex_wait_until(std::atomic<uint32_t> &word, uint32_t expected, const timespec *deadline) {
  // Wine may call pthread_exit from a signal handler during this wait. Use the
  // resolved pointer to avoid libc's noexcept declaration of syscall, which
  // would terminate forced unwinding instead of releasing the waiter's state.
  return rocjitsu::libc_passthrough().syscall(SYS_futex, &word, FUTEX_WAIT_BITSET_PRIVATE, expected,
                                              deadline, nullptr, FUTEX_BITSET_MATCH_ANY);
}

/// @brief Wake every waiter sleeping on @p word.
void futex_wake_all(std::atomic<uint32_t> &word) {
  (void)syscall(SYS_futex, &word, FUTEX_WAKE_PRIVATE, std::numeric_limits<int>::max(), nullptr,
                nullptr, 0);
}

/// @brief Connect to the invocation's AF_UNIX socket or the legacy default.
/// @returns A connected socket fd on success; -1 with errno set on failure.
/// @details Creates a FRESH socket for each attempt: POSIX leaves a stream
/// socket's state unspecified after a failed connect(), so a socket must not be
/// reused for a second connect(). Fails with ENAMETOOLONG rather than silently
/// truncating a path that does not fit sun_path, so a too-long runtime dir cannot
/// connect to an unintended (truncated) socket endpoint.
int try_connect(const std::string *runtime_dir, rocjitsu::PrivateKfdFd &owner,
                DeferredSignals &signals) {
  DeferCancellation guard;
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  {
    const std::string path =
        runtime_dir ? *runtime_dir + "/daemon.sock" : rocjitsu::rpc_default_socket_path();
    if (path.size() >= sizeof(addr.sun_path)) {
      errno = ENAMETOOLONG;
      return -1;
    }
    // A local-only invocation needs no probe descriptors. Keep a
    // missing socket distinct from exhaustion opening an existing one.
    if (rocjitsu::libc_passthrough().access(path.c_str(), F_OK) != 0 &&
        (errno == ENOENT || errno == ENOTDIR)) {
      return -1;
    }
    std::memcpy(addr.sun_path, path.c_str(), path.size());
  }
  const int sock = owner.ensure([] { return socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0); });
  if (sock < 0) {
    return -1;
  }
  // A full listen queue can leave connect blocked before the handshake.
  rocjitsu::PrivateKfdFd pin(rocjitsu::PrivateKfdFd::Mode::Busy);
  if (pin.pin(owner) < 0) {
    const int error = errno;
    owner = {};
    errno = error;
    return -1;
  }
  const int rc = guard.allow(
      signals,
      [&] { return connect(pin.get(), reinterpret_cast<sockaddr *>(&addr), sizeof(addr)); },
      [&] {
        pin = {};
        owner = {};
      });
  if (rc != 0) {
    int saved = errno;
    owner = {};
    errno = saved;
    return -1;
  }
  if (owner.get() < 0) {
    errno = EBADF;
    return -1;
  }
  return sock;
}

bool is_proc_maps_path(const char *path) {
  if (!path || !std::string_view(path).starts_with("/proc/")) {
    return false;
  }
  const std::string_view name(path);
  return name.ends_with("/maps") || name.ends_with("/smaps");
}

#ifdef __GLIBC__
void dispose_stream(FILE *stream);
#endif

// A fresh process can read another GPU client's maps. Keep the output
// counted until it becomes a public file or is closed on error.
// Fork handlers may hold the allocator while a maps reader drains a
// pipe. A new anonymous allocation can also land in a sparse GPU
// reservation. Borrow pages from the loaded image, as for worker stacks.
class ProcSnapshot {
public:
  void admit() { admission_.acquire(); }
  rocjitsu::PrivateKfdFd &file() { return file_; }
  std::optional<FileIdentity> identity;
  void finish() {
    // A reopened standard slot is visible to libc before return.
    // The original private writer supplies the only trusted identity.
    if (identity && file_) {
      const int saved = errno;
      with_deferred_signals([&] {
        const int fd = file_.get();
        file_.close_with([&] {
          rocjitsu::PrivateKfdFd::discard_if(
              fd, [&] { return rocjitsu::PrivateKfdFd::snapshot_identity(fd) == identity; });
          return 0;
        });
      });
      errno = saved;
    }
    file_.reset();
    clear();
    admission_.reset();
  }

  void rewrite_gpu_paths(std::string_view marker, std::string_view token_marker);
  std::string_view text() const { return {data_, size_}; }

  int append(std::string_view chunk) {
    if (chunk.size() > sizeof(pool_) - size_) {
      return ENOMEM;
    }
    if (size_ + chunk.size() > capacity_ && !grow(size_ + chunk.size())) {
      return ENOMEM;
    }
    if (!chunk.empty()) {
      std::memcpy(data_ + size_, chunk.data(), chunk.size());
    }
    size_ += chunk.size();
    return 0;
  }

private:
  // Lease aligned power-of-two groups. A larger group either contains
  // the old one or is disjoint. Claim both before moving any bytes.
  static constexpr size_t kBlock = 2U << 20;
  static constexpr size_t kBlocks = 64;
  alignas(65536) static inline char pool_[kBlock * kBlocks];
  static inline constinit std::atomic<uint64_t> busy_{0};
  uint64_t lease_ = 0;
  uint64_t moving_from_ = 0;

  bool grow(size_t bytes) {
    const size_t blocks = std::bit_ceil((bytes + kBlock - 1) / kBlock);
    const uint64_t group = UINT64_MAX >> (kBlocks - blocks);
    char *next = nullptr;
    // Publish ownership to exit cleanup before the potentially large
    // copy. An overlapping group contains the entire previous lease.
    with_deferred_signals([&] {
      auto busy = busy_.load();
      for (size_t first = 0; first < kBlocks; first += blocks) {
        const auto mask = group << first;
        while (!(busy & ~lease_ & mask)) {
          if (!busy_.compare_exchange_strong(busy, busy | mask)) {
            continue;
          }
          moving_from_ = lease_ & ~mask;
          lease_ = mask;
          next = pool_ + first * kBlock;
          return;
        }
      }
    });
    if (!next) {
      return false;
    }
    if (data_ && data_ != next) {
      std::memmove(next, data_, size_);
    }
    data_ = next;
    capacity_ = blocks * kBlock;
    release(moving_from_);
    return true;
  }

  static void release(uint64_t &lease) {
    if (!lease) {
      return;
    }
    const int saved = errno;
    with_deferred_signals([&] {
      const auto mask = std::exchange(lease, 0);
      syscall(SYS_madvise, pool_ + std::countr_zero(mask) * kBlock, std::popcount(mask) * kBlock,
              MADV_DONTNEED);
      busy_.fetch_and(~mask);
    });
    errno = saved;
  }

  void clear() {
    release(moving_from_);
    release(lease_);
    data_ = nullptr;
    capacity_ = size_ = 0;
  }
  rocjitsu::PrivateKfdFd::ForkPin admission_;
  rocjitsu::PrivateKfdFd file_{rocjitsu::PrivateKfdFd::Mode::Busy};
  char *data_ = nullptr;
  size_t size_ = 0, capacity_ = 0;
};

// Each replacement fits in its source span. Compact in place so even
// the render-node digits need no scratch allocation.
void ProcSnapshot::rewrite_gpu_paths(std::string_view marker, std::string_view token_marker) {
  constexpr std::string_view kDeleted = " (deleted)";
  constexpr std::string_view kMemfd = "/memfd:";
  constexpr auto backing = rocjitsu::kmd::kDeviceBackingNamePrefix;
  constexpr std::string_view kRender = "/dev/dri/renderD";
  constexpr std::string_view kShared = "/dev/dri/renderD-shared";
  static_assert(kRender.size() <= kMemfd.size() + backing.size());
  static_assert(kShared.size() <=
                5 + 2 * sizeof(rocjitsu::kmd::kDeviceTokenKeyPrefix) + kDeleted.size());

  auto input = text();
  size_t written = 0;
  auto emit = [&](std::string_view bytes) {
    std::memmove(data_ + written, bytes.data(), bytes.size());
    written += bytes.size();
  };
  while (!input.empty()) {
    if (input.starts_with(marker)) {
      emit("/dev/kfd");
      input.remove_prefix(marker.size());
      continue;
    }
    // ROCr identifies device-backed pages by their render-node minor.
    if (input.starts_with(kMemfd) && input.substr(kMemfd.size()).starts_with(backing)) {
      const auto digits = input.substr(kMemfd.size() + backing.size());
      const size_t n = digits.find_first_not_of("0123456789");
      if (n != 0 && n != digits.npos && digits.substr(n).starts_with(kDeleted)) {
        emit(kRender);
        emit(digits.substr(0, n));
        input = digits.substr(n + kDeleted.size());
        continue;
      }
    }
    // A System V marker survives IPC_RMID but carries no device minor.
    if (input.starts_with(token_marker)) {
      const auto suffix = input.substr(token_marker.size());
      constexpr auto n = rocjitsu::kmd::kDeviceTokenSlotHexDigits;
      if (suffix.find_first_not_of("0123456789abcdef") == n &&
          suffix.substr(n).starts_with(kDeleted)) {
        emit(kShared);
        input = suffix.substr(n + kDeleted.size());
        continue;
      }
    }
    const size_t n = std::min(input.size(), input.find('/', 1));
    emit(input.substr(0, n));
    input.remove_prefix(n);
  }
  size_ = written;
}

// Test-only files exercise split reads, scratch exhaustion and fork
// while draining a FIFO. Production never borrows an application file.
bool proc_input_fixture() {
#ifdef RJ_INTERPOSER_TEST_HOOKS
  return std::getenv("ROCJITSU_TEST_PROC_INPUT") != nullptr;
#else
  return false;
#endif
}

std::optional<int> open_proc_maps_snapshot(const char *path, int flags, ProcSnapshot &result,
                                           bool fixture) {
  constexpr std::string_view marker = "/memfd:rocjitsu_remote_kfd (deleted)";
  static constexpr auto token = [] {
    constexpr size_t digits =
        sizeof(rocjitsu::kmd::kDeviceTokenKeyPrefix) * 2 - rocjitsu::kmd::kDeviceTokenSlotHexDigits;
    std::array<char, 5 + digits> bytes{'/', 'S', 'Y', 'S', 'V'};
    auto key = rocjitsu::kmd::kDeviceTokenKeyPrefix >> rocjitsu::kmd::kDeviceTokenSlotBits;
    for (size_t i = 1; i <= digits; ++i) {
      bytes[bytes.size() - i] = "0123456789abcdef"[key & 15];
      key >>= 4;
    }
    return bytes;
  }();
  constexpr std::string_view token_marker(token.data(), token.size());
  constexpr auto backing = rocjitsu::kmd::kDeviceBackingNamePrefix;
  const auto needs_snapshot = [&](std::string_view text) {
    return text.find(marker) != text.npos || text.find(backing) != text.npos ||
           text.find(token_marker) != text.npos;
  };

  DeferCancellation guard;
  const int read_errno = errno;
  const auto scan = [&](rocjitsu::ProcReader fd) {
    if (!fixture) {
      // The spelling and the earlier statfs do not authorize a read.
      // Check the owned descriptor, in its own table, before touching
      // any bytes from a link that might have changed during open.
      struct statfs fs {};
      if (fd.invoke(SYS_fstatfs, &fs) < 0) {
        return errno;
      }
      if (fs.f_type != PROC_SUPER_MAGIC) {
        return EAGAIN;
      }
    }
#ifdef RJ_INTERPOSER_TEST_HOOKS
    if (auto hook = std::exchange(borrow_hook, nullptr))
      hook(fd.fd(), borrow_arg);
#endif
    // A pipe reader may open maps while a fork handler holds the
    // allocator lock. Probe seekable files on the stack and rewind
    // only for a GPU marker. Keep split markers across short reads.
    bool probe = fd.invoke(SYS_lseek, 0, SEEK_CUR) == 0;
    if (fixture && !probe) {
      if (int error = fd.await_input(flags))
        return error;
    }
    constexpr size_t overlap = std::max({marker.size(), backing.size(), token_marker.size()}) - 1;
    std::array<char, 8192> buffer;
    size_t tail = 0;
    for (;;) {
      const ssize_t n = fd.invoke(SYS_read, buffer.data() + tail, buffer.size() - tail);
      if (n < 0 && errno == EINTR)
        continue;
      if (n <= 0)
        return n == 0 ? 0 : errno;
      const std::string_view chunk(buffer.data(), tail + static_cast<size_t>(n));
      if (!probe) {
        if (rocjitsu::PrivateKfdFd::fork_in_runtime())
          return EAGAIN;
        if (const int error = result.append(chunk))
          return error;
      } else if (needs_snapshot(chunk)) {
        if (fd.invoke(SYS_lseek, 0, SEEK_SET) < 0)
          return errno;
        probe = false;
        tail = 0;
      } else {
        tail = std::min(chunk.size(), overlap);
        std::memmove(buffer.data(), chunk.end() - tail, tail);
      }
    }
  };
  // The isolated reader must also reach fstatfs without waiting
  // for a writer if a FIFO has replaced a link to procfs.
  const int probe_flags = fixture ? flags : flags | O_NONBLOCK;
  const int error = rocjitsu::read_proc_file(path, scan, probe_flags);
  if (error) {
    errno = error;
    return -1;
  }
#ifdef RJ_INTERPOSER_TEST_HOOKS
  if (!result.text().empty()) {
    test_fd_operation(-1);
  }
#endif
  if (!needs_snapshot(result.text())) {
    errno = read_errno;
    return std::nullopt;
  }

  if (rocjitsu::PrivateKfdFd::fork_in_runtime()) {
    errno = EAGAIN;
    return -1;
  }

  result.rewrite_gpu_paths(marker, token_marker);
  const auto contents = result.text();
  auto &output = result.file();
  bool low_slot;
  const int snapshot = output.create_snapshot(&low_slot);
  if (snapshot < 0) {
    if (!low_slot) {
      return -1;
    }
    if (rocjitsu::PrivateKfdFd::fork_in_runtime()) {
      errno = EAGAIN;
      return -1;
    }
    return rocjitsu::publish_private_snapshot(output, result.identity, contents.data(),
                                              contents.size());
  }
  if (rocjitsu::populate_backing_file(snapshot, contents.data(), contents.size(), true) != 0) {
    return -1;
  }
  result.identity = rocjitsu::PrivateKfdFd::snapshot_identity(snapshot);
  if (!result.identity) {
    return -1;
  }
  return output.reopen_snapshot();
}

void discard_unreturned_snapshot(int fd, FileIdentity identity);
void discard_unreturned_snapshot(FILE *stream, FileIdentity identity);

// Keep one admission from the first read through publication and
// buffer disposal. A fork between input and output must account
// for the scratch descriptor that this reader can still create.
template <typename Publish>
auto publish_proc_maps_snapshot(const char *path, int flags, Publish publish)
    -> std::optional<std::invoke_result_t<Publish, int, ProcSnapshot &>> {
  if (!is_proc_maps_path(path) || (flags & O_ACCMODE) != O_RDONLY ||
      (flags & (O_PATH | O_CREAT | O_TRUNC))) {
    return std::nullopt;
  }
  const bool fixture = proc_input_fixture();
  if (!fixture) {
    struct statfs fs {};
    if (syscall(SYS_statfs, path, &fs) != 0 || fs.f_type != PROC_SUPER_MAGIC) {
      return std::nullopt;
    }
  }
  ProcSnapshot output;
  std::optional<std::invoke_result_t<Publish, int, ProcSnapshot &>> result;
  DeferredSignals handoff;
  auto finish = [&] { output.finish(); };
  rocjitsu::with_native_cleanup(finish, [&] {
    output.admit();
    if (const auto fd = open_proc_maps_snapshot(path, flags, output, fixture)) {
      if (*fd >= 0) {
        // Publish the stream or file and detach the private owner
        // before allowing exit at either lock or scratch retirement.
        handoff.block();
        if (rocjitsu::PrivateKfdFd::snapshot_identity(*fd) != output.identity) {
          errno = EBUSY;
          result = publish(-1, output);
          return;
        }
      }
      result = publish(*fd, output);
    }
  });
  // Restoration can itself exit. Retire only an unreturned snapshot
  // that still refers to the scratch file, never a reused number.
  auto abandon = [&] {
    if (result && output.identity) {
      discard_unreturned_snapshot(*result, *output.identity);
    }
  };
  if (result) {
    rocjitsu::with_exit_cleanup(abandon, [&] { handoff.restore(); });
  }
  return result;
}

bool require_selected_daemon() {
  const char *require_selected = getenv(rocjitsu::kRpcRequireSelectedDaemonEnv);
  return require_selected && *require_selected && std::string_view(require_selected) != "0";
}

/// @brief Connect to the daemon for this invocation's resolved runtime directory.
/// @details Connects to <runtime_dir>/daemon.sock. Only when that directory does
/// not exist (legacy attach / daemon-only clients that share the well-known
/// location) does it fall back to rpc_default_socket_path(). The fallback is
/// gated on dir-absence rather than connect-failure so a daemon-mode app is
/// never silently cross-connected to an unrelated daemon at the shared well-known
/// socket if its own daemon's socket is transiently unavailable.
int connect_to_daemon(const std::string &runtime_dir, rocjitsu::PrivateKfdFd &owner,
                      DeferredSignals &signals) {
  int sock = try_connect(&runtime_dir, owner, signals);
  if (sock >= 0) {
    return sock;
  }
  // Preserve the per-PID connect() failure reason across the access() probe below:
  // access() overwrites errno on error and leaves it unspecified on success
  // (POSIX), so without saving it a caller that reaches the final `return -1`
  // would see an unrelated errno instead of the real connect failure.
  const int connect_errno = errno;

  // Fall back to the well-known socket only for invocations that never created a
  // per-PID directory (attach / daemon-only). access() goes through the real libc
  // so it does not re-enter this interposer's own path hooks. Gate strictly on the
  // dir genuinely not existing (ENOENT / a non-directory component, ENOTDIR): any
  // other error (EACCES/EPERM, transient IO) must NOT trigger the fallback, or a
  // daemon-mode client whose own dir is momentarily inaccessible could be silently
  // cross-connected to an unrelated daemon at the shared socket.
  const bool dir_absent = rocjitsu::libc_passthrough().access(runtime_dir.c_str(), F_OK) != 0 &&
                          (errno == ENOENT || errno == ENOTDIR);
  if (dir_absent && !require_selected_daemon()) {
    return try_connect(nullptr, owner, signals);
  }
  errno = connect_errno;
  return -1;
}

/// @brief Convert a kernel-style driver ioctl result into the libc ioctl(2)
/// return/`errno` contract.
///
/// @param r Driver result: `>= 0` on success, `-errno` on failure.
/// @returns @p r unchanged when non-negative; otherwise `-1` with `errno` set to
///          `-r`.
int kfd_ioctl_ret(int r) {
  if (r < 0) {
    errno = -r;
    return -1;
  }
  return r;
}

/// @brief Read the child-process rocjitsu config handoff from @p cfg_file.
///
/// @details The first line is the config path. DBT launches include the resolved
/// host KFD gpu_id on the second line.
std::optional<rocjitsu::config::DbtRuntimeConfigHandoff>
child_config_handoff(const std::string &cfg_file, int &error) {
  constexpr size_t kMaxHandoffSize = 64 * 1024;
  constexpr size_t kReadChunkSize = 4096;
  auto &real = rocjitsu::libc_passthrough();
  DeferCancellation guard;
  rocjitsu::PrivateKfdFd config(rocjitsu::PrivateKfdFd::Mode::Busy);
  int cfg_fd = config.ensure(
      [&] { return real.openat(AT_FDCWD, cfg_file.c_str(), O_RDONLY | O_CLOEXEC, 0); });
  if (cfg_fd < 0) {
    if (errno != ENOENT && errno != ENOTDIR) {
      error = errno;
    }
    return std::nullopt;
  }

  std::string contents;
  contents.reserve(kReadChunkSize);
  while (contents.size() < kMaxHandoffSize) {
    char buffer[kReadChunkSize];
    const size_t remaining = kMaxHandoffSize - contents.size();
    ssize_t bytes_read = 0;
    do {
      bytes_read = real.read(cfg_fd, buffer, std::min(sizeof(buffer), remaining));
    } while (bytes_read < 0 && errno == EINTR);
    if (bytes_read < 0) {
      error = errno;
      return std::nullopt;
    }
    if (bytes_read == 0) {
      break;
    }
    contents.append(buffer, static_cast<size_t>(bytes_read));
  }

  char extra = 0;
  ssize_t extra_bytes = 0;
  do {
    extra_bytes = real.read(cfg_fd, &extra, 1);
  } while (extra_bytes < 0 && errno == EINTR);
  if (extra_bytes < 0) {
    error = errno;
  }
  if (contents.empty() || extra_bytes != 0) {
    return std::nullopt;
  }

  return rocjitsu::config::parse_dbt_runtime_config_handoff(contents);
}

void *raw_mmap_syscall(void *addr, size_t length, int prot, int flags, int fd, off_t offset) {
  // syscall(2) is the libc wrapper, not a raw inline syscall instruction: on
  // kernel errors it returns -1 and sets errno. For mmap(2), success returns
  // the mapped address; for munmap(2), success returns exactly 0.
  long rc = syscall(SYS_mmap, addr, length, prot, flags, fd, offset);
  if (rc == -1) {
    return MAP_FAILED;
  }
  return reinterpret_cast<void *>(static_cast<uintptr_t>(rc));
}

void *raw_mremap_syscall(void *old_address, size_t old_size, size_t new_size, int flags,
                         void *new_address) {
  long rc = syscall(SYS_mremap, old_address, old_size, new_size, flags, new_address);
  if (rc < 0) {
    return MAP_FAILED;
  }
  return reinterpret_cast<void *>(static_cast<uintptr_t>(rc));
}

int raw_munmap_syscall(void *addr, size_t length) {
  long rc = syscall(SYS_munmap, addr, length);
  assert(rc == 0 || rc == -1);
  return static_cast<int>(rc);
}

void rj_sigsegv_handler(int, siginfo_t *, void *) {
  signal(SIGSEGV, SIG_DFL);
  raise(SIGSEGV);
}

__attribute__((constructor)) void rj_install_signal_handler() {
  struct sigaction sa {};
  sa.sa_sigaction = rj_sigsegv_handler;
  sa.sa_flags = SA_SIGINFO;
  sigaction(SIGSEGV, &sa, nullptr);
}

void preallocate_backing_fd_table() {
  // A late load may already share its descriptor table with application threads.
  // Skip that case: growth would still wait for RCU, and another thread could
  // replace a temporary descriptor or change the process limit. The optional
  // dynamic lookup keeps older libc versions supported without assuming that
  // their threading state is known.
  const char *single_threaded =
      static_cast<const char *>(dlsym(RTLD_DEFAULT, "__libc_single_threaded"));
  if (!single_threaded || !*single_threaded) {
    return;
  }
  struct rlimit original {};
  if (syscall(SYS_prlimit64, 0, RLIMIT_NOFILE, nullptr, &original) != 0) {
    return;
  }
  const bool raise_limit = original.rlim_cur <= SimulatedKfd::kBackingFdMin;
  if (raise_limit) {
    if (original.rlim_max <= SimulatedKfd::kBackingFdMin) {
      return;
    }
    // SimulatedKfd::open can raise a low soft limit later, after workers exist.
    // Temporarily lift it while this thread owns the process limit exclusively.
    struct rlimit temporary = original;
    temporary.rlim_cur = SimulatedKfd::kBackingFdMin + 1;
    if (syscall(SYS_prlimit64, 0, RLIMIT_NOFILE, &temporary, nullptr) != 0) {
      return;
    }
  }
  // Use only raw syscalls until the limit is restored: no callback can create a
  // thread while the process limit differs from the application's setting.
  const int temporary_fd =
      static_cast<int>(syscall(SYS_openat, AT_FDCWD, "/dev/null", O_RDONLY | O_CLOEXEC, 0));
  if (temporary_fd >= 0) {
    const int high_fd = static_cast<int>(
        syscall(SYS_fcntl, temporary_fd, F_DUPFD_CLOEXEC, SimulatedKfd::kBackingFdMin));
    if (high_fd >= 0) {
      syscall(SYS_close, high_fd);
    }
    syscall(SYS_close, temporary_fd);
  }
  if (raise_limit && syscall(SYS_prlimit64, 0, RLIMIT_NOFILE, &original, nullptr) != 0) {
    std::fprintf(stderr, "rocjitsu: cannot restore descriptor limit: %s\n", std::strerror(errno));
  }
}

/// @brief All mutable interposer state.
class InterposerContext {
public:
  /// @brief Which backend holds the open reference for an application KFD descriptor.
  enum class KfdBackend : uint8_t { Local, Remote };

  static inline thread_local bool in_construction = false;

  /// @brief Hold in_construction for a scope, restoring it on every exit path.
  ///
  /// @details Clearing the flag by hand is a fail-OPEN hazard rather than a leak:
  /// while it is set this thread bypasses path redirection entirely, so a throw that
  /// skipped a clear would leave the thread opening the HOST's real device nodes for
  /// the rest of its life -- the exact outcome the child gate exists to prevent.
  /// Restores the previous value rather than clearing, so a nested construction
  /// cannot end the outer one's scope early.
  class ConstructionScope {
  public:
    ConstructionScope() : previous_(in_construction) { in_construction = true; }
    ~ConstructionScope() { in_construction = previous_; }
    ConstructionScope(const ConstructionScope &) = delete;
    ConstructionScope &operator=(const ConstructionScope &) = delete;

  private:
    bool previous_;
  };

  static rocjitsu::LibcPassthrough &real() { return rocjitsu::libc_passthrough(); }
  static InterposerContext &ctx;

  static void init() {
    // Grow the descriptor table before the backend starts worker threads. Growing
    // a shared Linux descriptor table for the first high backing descriptor can
    // wait for an RCU grace period. Keep the driver's existing descriptor range;
    // only the table capacity survives these temporary descriptors. Failure is
    // harmless, including when the hard descriptor limit excludes that range.
    const int saved_errno = errno;
    preallocate_backing_fd_table();
    errno = saved_errno;
    new (storage_) InterposerContext();
    ctx.owner_pid_ = getpid();
    // Record the HOST KFD device identity once, here, while single-threaded and
    // before real().resolve() flips the gate. A forked child compares a resolved
    // open target against this to decide whether it is about to touch real GPU
    // hardware. Captured as an immutable dev_t rather than a pathname because only
    // identity survives symlinks, chained aliases, dirfd-relative spellings and
    // bind mounts; a name comparison does not. Absent host KFD leaves it 0, which
    // matches nothing.
    {
      struct stat kfd_st {};
      if (::stat("/dev/kfd", &kfd_st) == 0 && S_ISCHR(kfd_st.st_mode)) {
        ctx.host_kfd_rdev_ = kfd_st.st_rdev;
      }
    }
    // Resolve the per-invocation runtime directory once here, in the library
    // constructor: this runs single-threaded before any app code (and thus before
    // any app fork). Writing it once here keeps invocation_runtime_dir() an
    // immutable, lock-free read and closes two hazards a lazy resolve would have:
    // (1) a data race — the accessor is reached from paths holding different locks
    // (remote_mutex_ vs init_mutex_); (2) an empty-at-fork window — a child the app
    // forks inherits this populated string and reconnects to the parent's daemon,
    // instead of recomputing rpc_invocation_runtime_dir(child_pid) and missing it.
    //
    // Prefer the dir the launcher exported before execvp: every descendant
    // (including grandchildren spawned through wrappers like ctest, whose PID
    // differs from the launcher's) inherits the exact directory holding
    // config_path/daemon.sock. Attach mode uses the same variable to name the
    // selected daemon runtime directory and sets ROCJITSU_REQUIRE_SELECTED_DAEMON
    // so that selection cannot fall back to the default daemon after validation.
    // Fall back to this process's PID-scoped default only when no launcher set the
    // variable.
    // Assigned before resolve() (which flips real().ready() true, the gate every
    // interposed entry point checks) so no reader can observe an empty value.
    // Treat an unset OR empty $ROCJITSU_INVOCATION_DIR as "no launcher dir": an
    // empty value would otherwise leave invocation_runtime_dir_ empty, so
    // connect_to_daemon() would target "/daemon.sock" and access("") would probe
    // the CWD — either mis-gating the fallback or connecting to an unintended
    // socket. Fall back to this process's PID-scoped default in that case.
    const char *dir = getenv(rocjitsu::kRpcInvocationDirEnv);
    if (dir && *dir) {
      ctx.invocation_runtime_dir_ = new const std::string(dir);
    } else {
      ctx.invocation_runtime_dir_ =
          new const std::string(rocjitsu::rpc_invocation_runtime_dir(getpid()));
    }
    // A child may start its own backend only if none was ever started in the
    // parent. Forkserver workers satisfy this condition; a process that already
    // used a GPU may hold driver locks across blocking waits and still requires
    // exec. Never try to drain or destroy that inherited backend state.
    // Initialize the mapping lock before registering the handler, so the child cannot
    // inherit a function-local initialization guard in progress.
    (void)rocjitsu::host_mapping_lock();
    const int fork_error = pthread_atfork(
        [] {
          if (!ctx.backend_started_.load(std::memory_order_acquire) && ctx.owner_pid_ == getpid()) {
            rocjitsu::PrivateKfdFd::prepare_fork();
          }
#ifdef RJ_INTERPOSER_TEST_HOOKS
          test_fd_operation(-1);
#endif
        },
        rocjitsu::PrivateKfdFd::parent_after_fork, reset_unused_context_after_fork);
    if (fork_error != 0) {
      std::fprintf(stderr, "rocjitsu: cannot register fork child initialization: %s\n",
                   std::strerror(fork_error));
    }
    real().resolve();
    // A library loaded with RTLD_LOCAL can still serve the C VM API while
    // libc owns the application's mappings. Enable the index only when our
    // mapping entry points actually own the process's global bindings.
    Dl_info interposer{};
    if (dladdr(reinterpret_cast<void *>(&init), &interposer)) {
      const auto owns = [&](const char *symbol) {
        Dl_info resolved{};
        return dladdr(dlsym(RTLD_DEFAULT, symbol), &resolved) &&
               resolved.dli_fbase == interposer.dli_fbase;
      };
      rocjitsu::host_mapping_lock().set_mapping_changes_observed(std::ranges::all_of(
          std::array{"mmap", "mmap64", "munmap", "mremap", "shmat", "shmdt"}, owns));
      if (std::ranges::all_of(std::array{"dup2", "dup3", "close"}, owns)) {
        rocjitsu::PrivateKfdFd::observe_replacements();
      }
    }
    // Keep generated topology and proc snapshots independent of limits lowered
    // by application code before its first GPU call. Inherited hard limits on
    // GPU backing are handled by the keeper's shared-RAM fallback.
    rocjitsu::prepare_memory_keeper();
  }

  /// @brief Conservatively detect real GPU descriptors inherited outside this backend.
  /// @details Only raw syscalls and stack storage are used in the child handler.
  static bool inherits_real_gpu_descriptor() {
    const int directory = static_cast<int>(
        syscall(SYS_openat, AT_FDCWD, "/proc/self/fd", O_RDONLY | O_DIRECTORY | O_CLOEXEC, 0));
    if (directory < 0) {
      return true;
    }
    struct DirectoryEntry {
      uint64_t inode;
      int64_t offset;
      uint16_t record_size;
      uint8_t type;
      char name[1];
    };
    alignas(DirectoryEntry) char entries[4096];
    bool found = false;
    for (;;) {
      const long count = syscall(SYS_getdents64, directory, entries, sizeof(entries));
      if (count < 0 && errno == EINTR) {
        continue;
      }
      if (count <= 0) {
        found = count < 0;
        break;
      }
      for (long offset = 0; offset < count;) {
        const DirectoryEntry *entry = reinterpret_cast<const DirectoryEntry *>(entries + offset);
        if (entry->record_size < offsetof(DirectoryEntry, name) + 2 ||
            entry->record_size > count - offset) {
          found = true;
          break;
        }
        const char *name = entries + offset + offsetof(DirectoryEntry, name);
        offset += entry->record_size;
        if (*name < '0' || *name > '9') {
          continue;
        }
        int fd = 0;
        for (const char *digit = name; *digit >= '0' && *digit <= '9'; ++digit) {
          fd = fd * 10 + (*digit - '0');
        }
        struct stat info {};
        long status;
        do {
          status = syscall(SYS_fstat, fd, &info);
        } while (status < 0 && errno == EINTR);
        // An unclassified inherited descriptor may be a real GPU device.
        if (status < 0 || is_real_gpu_device(info, ctx.host_kfd_rdev_)) {
          found = true;
          break;
        }
      }
      if (found) {
        break;
      }
    }
    (void)syscall(SYS_close, directory);
    return found;
  }

  /// @brief Give a forkserver child fresh interposer state before any GPU use.
  /// @details No inherited mutex is acquired or destroyed. The backend flag is
  /// monotonic and is set before starting local or remote initialization. All
  /// remaining context state is bookkeeping; immutable launch metadata can be
  /// shared across fork. This handler does not run for vfork/posix_spawn.
  static void reset_unused_context_after_fork() {
    if (!rocjitsu::PrivateKfdFd::stable_after_fork() || ctx.backend_started()) {
      return;
    }
    const int saved_errno = errno;
    const bool inherited_gpu = inherits_real_gpu_descriptor();
    errno = saved_errno;
    if (inherited_gpu) {
      return;
    }
    const std::string *invocation_dir = ctx.invocation_runtime_dir_;
    const dev_t host_kfd = ctx.host_kfd_rdev_;
    new (storage_) InterposerContext();
    ctx.invocation_runtime_dir_ = invocation_dir;
    ctx.host_kfd_rdev_ = host_kfd;
    in_construction = false;
    rocjitsu::reset_host_mapping_lock_after_fork();
    rocjitsu::PrivateKfdFd::reset_lock_after_fork();
    PrivateDrmFd::reset_lock_after_fork();
    ctx.owner_pid_ = getpid();
  }

  std::shared_ptr<LinuxKfd> driver() const {
    std::lock_guard lock(publish_mutex_);
    return active_driver_;
  }
  void publish_driver(std::shared_ptr<LinuxKfd> driver) {
    // Let the displaced driver die AFTER the lock is dropped. If the swap ever drops
    // the last reference, its deleter runs -- for the guest driver that is engine
    // exit, thread join and VM destroy -- and publish_mutex_ is the innermost lock,
    // taken by every reader. Today the callers always keep a second owner alive
    // across the swap, but that is an invariant of the call sites rather than of
    // this function, and it is cheaper to not depend on it.
    std::shared_ptr<LinuxKfd> displaced;
    {
      std::lock_guard lock(publish_mutex_);
      displaced = std::exchange(active_driver_, std::move(driver));
    }
    if (displaced) {
      auto lifecycle = lock_fd_lifecycle();
      local_event_.reset();
      std::lock_guard lock(fd_mutex_);
      release_unused_event_probe();
    }
  }
  class RemoteUnmapper;

  /// @brief Publish (or clear) the active remote driver.
  /// @details Caller MUST hold remote_mutex_. That is what makes the compound
  /// create+open and teardown sequences atomic with respect to every reader that
  /// takes remote_mutex_; publish_mutex_ alone would only make the pointer swap
  /// itself safe. Both call sites -- get_or_create_remote() and
  /// teardown_remote_locked() -- hold it.
  void publish_remote(std::shared_ptr<RemoteDriver> remote,
                      std::shared_ptr<RemoteUnmapper> queue = {}) {
    std::shared_ptr<RemoteDriver> displaced;
    {
      std::lock_guard lock(publish_mutex_);
      if (unmapper_) {
        unmapper_->stop();
      }
      queue.swap(unmapper_);
      displaced = std::exchange(remote_, std::move(remote));
    }
    // Destroyed here, outside publish_mutex_, for the reason publish_driver() gives.
  }

  bool backend_started() const { return backend_started_.load(std::memory_order_acquire); }

  /// @brief True if the active driver is the local SimulatedKfd (not remote/guest).
  bool driver_is_simulated() { return dynamic_cast<SimulatedKfd *>(driver().get()) != nullptr; }
  bool initialized() const { return driver() != nullptr || remote() != nullptr; }

  void retain_failed_local_vm(rj_vm_t *vm) {
    rj_vm_t *head = pending_vm_destroys_.load(std::memory_order_relaxed);
    do {
      vm->pending_destroy_next = head;
    } while (!pending_vm_destroys_.compare_exchange_weak(head, vm, std::memory_order_release,
                                                         std::memory_order_relaxed));
  }

  void retry_failed_local_vms() {
    rj_vm_t *current = pending_vm_destroys_.exchange(nullptr, std::memory_order_acquire);
    while (current) {
      rj_vm_t *next = current->pending_destroy_next;
      current->pending_destroy_next = nullptr;
      if (rj_vm_destroy_checked(current) != ROCJITSU_STATUS_SUCCESS) {
        retain_failed_local_vm(current);
      }
      current = next;
    }
  }

  bool has_failed_local_vm() const {
    return pending_vm_destroys_.load(std::memory_order_acquire) != nullptr;
  }

#ifdef RJ_INTERPOSER_TEST_HOOKS
  void (*on_kfd_start_for_testing)(int, void *) = nullptr;
  void *kfd_start_arg_for_testing = nullptr;

  bool waiting_for_local_vm_close_for_testing() const {
    return waiting_for_local_vm_close_.load(std::memory_order_acquire);
  }
#endif

  /// @brief Record a process-exit shutdown request from the DSO finalizer.
  /// @details As an LD_PRELOAD library, librocjitsu.so can be finalized before HIP
  /// and ROCR. If they still hold app-facing KFD descriptors, this request stays
  /// pending and the VM is kept alive; their later close paths complete it. If the
  /// simulator is already idle, this tears the VM down now unless statistics
  /// or a provider need the exit status from finish_local_vm().
  void request_local_vm_shutdown() {
    retry_failed_local_vms();
    // Declared before the lock so it is destroyed AFTER the lock is dropped; see
    // DoomedLocalVm.
    DoomedLocalVm doomed;
    {
      std::lock_guard lock(init_mutex_);
      shutdown_requested_ = true;
      doomed = shutdown_local_vm_if_idle_locked();
    }
  }

  /// @brief Finish the local VM after the application and runtime finalizers.
  /// @details Runtime finalizers can submit a final barrier, so the early DSO
  /// shutdown request must leave the engine running while client references
  /// remain. This process-exit callback lets providers drain before joining the
  /// engine, closing leaked clients and exporting any statistics.
  void finish_local_vm(int exit_status) {
    // The main thread's fallback TLS caches may already have been destroyed.
    const rocjitsu::amdgpu::LegacyAddressSpace::ScopedPteCache translation_cache;
    const SimulatedKfd::ScopedIngressCache ingress_cache;
    const rocjitsu::amdgpu::GpuVmAccessBatchGuard::ScopedCache execution_cache;
    std::shared_ptr<rj_vm_t> vm;
    std::optional<pthread_t> thread;
    {
      std::lock_guard lock(init_mutex_);
      if (!local_vm_needs_exit_status_locked()) {
        return;
      }
      shutdown_requested_ = true;
      vm = local_vm_;
      thread = std::exchange(local_vm_thread_, std::nullopt);
    }
    if (exit_status == 0) {
      rocjitsu::request_vm_shutdown(vm.get(), "local process shutdown");
    } else {
      rj_vm_request_exit(vm.get(), "local process failed");
    }
    if (thread) {
      pthread_join(*thread, nullptr);
    }
    if (rj_vm_close_all_devices(vm.get()) != ROCJITSU_STATUS_SUCCESS && vm->vm->statistics()) {
      vm->vm->statistics()->value.mark_incomplete();
    }
    for (uint32_t gpu = 0; gpu < vm->vm->num_socs(); ++gpu) {
      vm->vm->soc(gpu)->mark_statistics_incomplete_if_pending();
      vm->vm->soc(gpu)->release_vm_resources();
    }
    vm->vm->finish_statistics();
  }

  /// @brief Create the backend and retain the application reference under
  /// the same lock as the finalizer's idle check.
  int open_local() {
    int fd;
    DisplacedFd displaced;
    {
      std::lock_guard lock(init_mutex_);
      auto drv = get_or_create_locked();
      if (!drv) {
        errno = ENODEV;
        return -1;
      }
      if (!drv->open_local_process()) {
        return -1;
      }
      {
        // A startup plugin can itself call dup2. Serialize only the backing
        // lookup, kernel duplication and publication with fixed replacements.
        auto lifecycle = lock_fd_lifecycle();
        const int backing = drv->ensure_app_backing();
        // The legacy probe uses dup3 into a reserved slot. Allocate it
        // before the public fd so it remains in range if the caller lowers
        // RLIMIT_NOFILE to the last public slot.
        fd = -1;
        if (backing >= 0) {
          if (auto file = prepare_kfd(backing, KfdBackend::Local,
                                      dynamic_cast<SimulatedKfd *>(drv.get()))) {
            const auto closing = rocjitsu::PrivateKfdFd::before_open();
            fd = real().fcntl(backing, F_DUPFD_CLOEXEC, 0);
            rocjitsu::PrivateKfdFd::delivered(fd, closing);
            if (fd >= 0) {
              displaced = publish_fd(fd, file);
            }
          }
        }
      }
      if (fd < 0) {
        const int error = errno;
        drv->undo_local_open();
        errno = error;
        return -1;
      }
    }
    reconcile_dup_target(std::move(displaced));
    return fd;
  }

  /// @brief Release one app-facing local KFD reference (the close/dup teardown path).
  /// @details Drops the driver's counted reference and, if a process-exit shutdown
  /// is pending and the simulator is now idle, tears the VM down — all under
  /// init_mutex_. The close() and the destroy MUST be in one critical section: the
  /// active driver is a raw pointer owned by state a concurrent
  /// request_local_vm_shutdown()/release_local_open() can free, so dropping the
  /// lock between close() and the idle check would let another thread destroy the
  /// VM and leave this thread calling into freed memory. init_mutex_ is only ever
  /// taken by the construction/shutdown paths (never by the engine or ioctl paths),
  /// so holding it across the driver close() introduces no lock-order inversion.
  /// @return The driver's close status; failed final maintenance remains owned
  /// by the KFD pending-close record and, if needed, the retained local VM.
  int release_local_open() {
    retry_failed_local_vms();
    // Declared before the lock so it is destroyed AFTER the lock is dropped; see
    // DoomedLocalVm.
    DoomedLocalVm doomed;
    int close_result = 0;
    {
      std::lock_guard lock(init_mutex_);
      auto active_driver = driver();
      // Cancel BEFORE the close, not after. This close may be the last app reference,
      // and the driver's own close() then tears the process down -- after which
      // begin_local_shutdown() has nothing left to find. A thread parked in
      // WAIT_EVENTS would be woken by the destructive path with -EBADF instead of the
      // benign timeout its caller re-polls on, and a thread parked on the debugger
      // handshake would not be released at all and would hold its driver snapshot for
      // the whole handshake deadline. Gated on shutdown_requested_, which is only ever
      // set and never cleared, so an ordinary close is untouched: cancelling early is
      // sound exactly when the process is already on its way out.
      if (active_driver && shutdown_requested_) {
        active_driver->begin_local_shutdown();
      }
      if (active_driver) {
        errno = 0;
        close_result = active_driver->close();
        if (close_result == -1) {
          close_result = -(errno != 0 ? errno : EIO);
        }
      }
      if (shutdown_requested_) {
        doomed = shutdown_local_vm_if_idle_locked();
      }
    }
    auto teardown_status = doomed.close_status;
    // A last owner can run checked VM destruction here. It must finish outside
    // init_mutex_ but before a final fd close chooses its return status. An
    // in-flight ioctl/mmap may still own an aliasing driver snapshot, so wait
    // until its last release runs the VM deleter. Driver code never re-enters
    // this interposer while holding such a snapshot.
    doomed = DoomedLocalVm{};
    if (teardown_status) {
      int status = teardown_status->load(std::memory_order_acquire);
      while (status == kLocalVmClosePending) {
#ifdef RJ_INTERPOSER_TEST_HOOKS
        waiting_for_local_vm_close_.store(true, std::memory_order_release);
#endif
        teardown_status->wait(kLocalVmClosePending, std::memory_order_acquire);
        status = teardown_status->load(std::memory_order_acquire);
      }
#ifdef RJ_INTERPOSER_TEST_HOOKS
      waiting_for_local_vm_close_.store(false, std::memory_order_release);
#endif
      if (close_result == 0) {
        close_result = status;
      }
    }
    return close_result;
  }

  /// @brief Take a lifetime-extending snapshot of the active remote driver.
  /// @details The returned shared_ptr keeps the RemoteDriver alive for as long as
  /// the caller holds it, even if a concurrent teardown_remote() clears remote_.
  std::shared_ptr<RemoteDriver> remote() const {
    std::lock_guard lock(publish_mutex_);
    return remote_;
  }

  /// @brief The per-invocation runtime directory for this process image.
  /// @details Populated once in init() before any thread or app fork, so this is
  /// a lock-free immutable read. A forked app child inherits the parent's value
  /// (the child never mutates it) and thus would reconnect to
  /// the same daemon rather than recomputing a dir under its own PID.
  const std::string &invocation_runtime_dir() const { return *invocation_runtime_dir_; }

  bool owned_by_current_process() const { return owner_pid_ == getpid(); }
  /// @brief st_rdev of the host's real KFD, or 0 when the host has none.
  [[nodiscard]] dev_t host_kfd_rdev() const { return host_kfd_rdev_; }

  // No lock needed: the snapshot keeps the RemoteDriver alive, and its handshake
  // metadata (topology/drm paths, gpu_info) is immutable after open() — close()
  // does not clear it — so this read never races a concurrent teardown. Callers
  // that need BOTH the topology and drm paths together must take a single
  // remote() snapshot and read both from it (see redirect_sysfs_path), so the two
  // paths can't come from different RemoteDrivers across a teardown/reconnect.
  std::string remote_drm_path() {
    auto active_remote = remote();
    return active_remote ? std::string(active_remote->drm_path()) : std::string{};
  }

  /// @brief Retain one remote open reference if a remote connection is live.
  /// @details Combined check-and-retain under remote_mutex_ so a concurrent
  /// last-release+teardown cannot slip between "is a remote live?" and the
  /// increment and resurrect a torn-down connection. Returns true if a reference
  /// was added (i.e. a remote is active). Mirrors the local path, where
  /// reserve_dup_backend() runs the classify+retain under init_mutex_, so a
  /// concurrent teardown cannot interleave with it.
  bool retain_remote_open_if_active() {
    std::lock_guard lock(remote_mutex_);
    if (!remote()) {
      return false;
    }
    remote_open_refs_.fetch_add(1, std::memory_order_acq_rel);
    return true;
  }

  // Decrement and unpublish together. A later open may use a new
  // connection as soon as this lock is released.
  std::shared_ptr<RemoteDriver> drop_remote_reference() {
    std::lock_guard lock(remote_mutex_);
    const int prev = remote_open_refs_.load(std::memory_order_acquire);
    if (prev <= 0) {
      return {};
    }
    remote_open_refs_.store(prev - 1, std::memory_order_release);
    return prev == 1 ? teardown_remote_locked() : nullptr;
  }

  // No application file remains. An exiting thread cannot wait for
  // RPC_CLOSE, even if an event poll or an unmap still owns a snapshot.
  static void abandon_remote(std::shared_ptr<RemoteDriver> dead) {
    if (dead) {
      dead->abandon_close();
    }
  }

  int release_remote_open(const DeferCancellation *guard = nullptr) {
    auto dead = drop_remote_reference();
    // The detached snapshot owns the connection through the blocking RPC.
    if (dead) {
      if (guard) {
        return guard->allow([&] { return dead->close(); },
                            [&] { abandon_remote(std::move(dead)); });
      }
      if (retirement_) {
        assert(!retirement_->dead);
        retirement_->dead = std::move(dead);
        return 0;
      }
      return dead->close();
    }
    return 0;
  }

  /// @brief Open a new application descriptor on the shared RPC connection.
  /// An absent connection permits local fallback. Once connected, return
  /// the fd or the allocation error without switching backends.
  std::optional<int> get_or_create_remote(const DeferCancellation &guard) {
    backend_started_.store(true, std::memory_order_release);
    DeferredSignals startup;
    uint64_t stamp = 0;
    DisplacedFd displaced;
    // Keep the transaction masked, except at the connect and handshake
    // waits with cleanup armed. Both daemon workers inherit this mask.
    startup.block();
    auto publish = [&]() -> std::optional<int> {
      std::unique_lock lock(remote_mutex_);
      auto active_remote = remote();
      const bool first = !active_remote;
      if (first) {
        auto allocation_failed = [](int error) {
          return error == EBADF || error == EMFILE || error == ENFILE || error == EBUSY ||
                 error == ENOMEM;
        };
        rocjitsu::PrivateKfdFd socket;
        int sock = guard.allow(
            [&] { return connect_to_daemon(invocation_runtime_dir(), socket, startup); },
            [&] { lock.unlock(); });
        if (sock < 0) {
          if (allocation_failed(errno)) {
            return -1;
          }
          return std::nullopt;
        }
        active_remote = std::make_shared<RemoteDriver>(std::move(socket), [] {
          std::fprintf(stderr, "rocjitsu: daemon connection lost; exiting native process\n");
          std::_Exit(EXIT_FAILURE);
        });
        // Nothing is published yet. If the caller abandons the handshake,
        // discard the connection and let the next opener try from scratch.
        const int result = guard.allow([&] { return active_remote->open_connection(startup); },
                                       [&] {
                                         active_remote.reset();
                                         lock.unlock();
                                       });
        if (result < 0) {
          // A lost socket or exhausted descriptor table must not turn
          // a connected daemon open into a different backend.
          active_remote.reset();
          errno = -result;
          if (allocation_failed(-result) || require_selected_daemon()) {
            return -1;
          }
          return std::nullopt;
        }
      }

      // Only the synthetic fd allocation and publication need the fd lock.
      // Never wait for the daemon while blocking descriptor operations.
      auto lifecycle = lock_fd_lifecycle();
      const int fd = active_remote->reissue_synthetic_kfd_fd();
      if (fd < 0) {
        return -1;
      }
      auto file = prepare_kfd(fd, KfdBackend::Remote, false);
      std::shared_ptr<RemoteUnmapper> queue;
      // Arm the fatal callback only after every other startup step succeeds.
      if (!file || (first && (!(queue = RemoteUnmapper::start()) ||
                              active_remote->start_disconnect_monitor() != 0))) {
        const int error = errno;
        if (queue) {
          queue->stop();
        }
        file.reset();
        real().close(fd);
        errno = error;
        return -1;
      }
      remote_open_refs_.fetch_add(1, std::memory_order_acq_rel);
      if (first) {
        publish_remote(active_remote, std::move(queue));
      }
      displaced = publish_fd(fd, file);
      stamp = publication(fd);
      return fd;
    };
    const auto opened = publish();
    if (!opened || *opened < 0) {
      startup.restore();
      return opened;
    }
    const int fd = *opened;
    // Restoration may exit before the opener receives the fd.
    // Only retire our publication, even if the handler reused it.
    auto abandon = [&] {
      auto lifecycle = lock_fd_lifecycle();
      if (wait_for_fds(lifecycle, fd) && publication(fd) == stamp && has_live_route(fd)) {
        auto retired = publish_route(fd, {}, false);
        close_unlocked(fd, lifecycle);
        // A thread already exiting cannot wait for a close reply.
        // Disconnect on last release, as for an abandoned handshake.
        if (retired.kfd) {
          abandon_remote(drop_remote_reference());
        }
      }
    };
    rocjitsu::with_exit_cleanup(abandon, [&] {
      retire_references(startup, DeferCancellation{},
                        [&] { return reconcile_dup_target(std::exchange(displaced, {})); });
#ifdef RJ_INTERPOSER_TEST_HOOKS
      test_fd_operation(fd);
#endif
      startup.restore();
    });
    return fd;
  }

  std::string redirect(const char *path) {
    auto d = driver();
    return d ? d->redirect_sysfs_path(path) : std::string{};
  }

  std::string redirect_sysfs_path(const char *path) {
    if (!path) {
      return {};
    }

    std::string_view sv(path);
    if (!sv.starts_with("/sys/class/drm") && !sv.starts_with("/sys/devices/virtual/kfd") &&
        !sv.starts_with("/sys/class/kfd")) {
      return {};
    }

    if (!initialized()) {
      get_or_create();
    }

    // Read topology and drm paths from ONE remote snapshot so a concurrent
    // teardown/reconnect between the two reads cannot combine a topology path from
    // one RemoteDriver with a drm path from another (or an empty one). The
    // metadata is immutable-after-open, so a single live snapshot is consistent.
    if (auto active_remote = remote()) {
      std::string remote_topology(active_remote->topology_path());
      if (!remote_topology.empty()) {
        std::string redirected = LinuxKfd::redirect_sysfs_root_path(
            path, remote_topology, std::string(active_remote->drm_path()));
        if (!redirected.empty()) {
          return redirected;
        }
      }
    }

    return redirect(path);
  }

  class PrivateDrmFd;
  struct KfdFd {
    KfdBackend backend;
    std::shared_ptr<PrivateDrmFd> event;
    std::optional<FileIdentity> guest;
  };

  /// @brief Look up an application descriptor, including the original open.
  std::optional<KfdBackend> kfd_backend_of(int fd) {
    std::lock_guard lock(fd_mutex_);
    const auto *file = kfd_file_locked(fd);
    return file ? std::optional(file->backend) : std::nullopt;
  }

  struct KfdRoute {
    std::shared_ptr<LinuxKfd> local;
    std::shared_ptr<RemoteDriver> remote;
    int error = 0;
  };

  /// Snapshot the backend while the fd entry still pins its generation.
  /// Drop the table lock before dispatch, including blocking WAIT_EVENTS.
  KfdRoute lookup_kfd(int fd) {
    if (fd < 0) {
      return {};
    }
    std::lock_guard lock(fd_mutex_);
    int error = 0;
    const auto *file = kfd_file_locked(fd, &error);
    if (!file) {
      return {nullptr, nullptr, error};
    }
    if (file->backend == KfdBackend::Remote) {
      return {nullptr, remote()};
    }
    return {driver(), nullptr};
  }

  /// @brief Transfer one counted reference to the fd table, or remove the
  /// entry on close or replacement with an ordinary descriptor.
  /// @details Caller holds the fd lifecycle lock through the kernel operation
  /// and this update. Release the displaced reference only after unlocking.
  [[nodiscard]] std::optional<KfdBackend> replace_kfd_locked(int fd,
                                                             const std::optional<KfdFd> &file) {
    auto it = kfd_fds_.find(fd);
    std::optional<KfdBackend> displaced;
    if (it != kfd_fds_.end()) {
      displaced = it->second.backend;
    }
    if (file) {
      kfd_fds_.insert_or_assign(fd, *file);
    } else if (displaced) {
      kfd_fds_.erase(it);
      release_unused_event_probe();
    }
    return displaced;
  }

  /// @brief Retain one open reference on a specific backend.
  /// @returns true if a reference was acquired; false if that backend is no
  /// longer active (local VM gone, or remote torn down). Mirrors release_backend.
  /// @details The Local branch dereferences the driver; the caller
  /// holds init_mutex_ across this call, so a
  /// concurrent teardown cannot free the driver between the load and
  /// retain_local_open(). retain_local_open() reports false if the local process
  /// was already torn down (a racing last-close).
  bool retain_backend(KfdBackend backend) {
    if (backend == KfdBackend::Local) {
      auto d = driver();
      return d && d->retain_local_open();
    }
    return retain_remote_open_if_active();
  }

  /// @brief Release one open reference on the recorded backend.
  /// @details Local dups release the local process refcount; remote dups release
  /// the daemon connection refcount. release_remote_open() is a no-op when no
  /// remote reference is live, so a release that races a teardown is harmless.
  int release_backend(KfdBackend backend, const DeferCancellation *guard = nullptr) {
    if (backend == KfdBackend::Local) {
      return release_local_open();
    }
    return release_remote_open(guard);
  }

  /// @brief Pin a candidate backend before taking the fd lifecycle lock.
  /// @details An ordinary dup should never have to wait for VM initialization.
  /// The caller rechecks the source under the lifecycle lock even if the
  /// preliminary lookup found no KFD descriptor.
  [[nodiscard]] bool reserve_dup_backend(int src_fd, std::optional<KfdBackend> &reserved) {
    reserved = kfd_backend_of(src_fd);
    if (!reserved) {
      return true;
    }

    // Serialize the retain with the local shutdown decision. Distinguish a
    // retired backend from an ordinary fd, so a failed retain cannot spin.
    std::lock_guard lock(init_mutex_);
    reserved = kfd_backend_of(src_fd);
    return !reserved || retain_backend(*reserved);
  }

  /// @brief Unpublish the connection on the last release under remote_mutex_.
  /// Each live KFD fd and DRM lease pins the connection. No application fd
  /// remains to close here, and a recycled number may already have a new owner.
  [[nodiscard]] std::shared_ptr<RemoteDriver> teardown_remote_locked() {
    auto active_remote = remote();
    publish_remote(nullptr);
    return active_remote;
  }

  void track_sysfs(int fd, const std::string &path) {
    std::lock_guard lock(fd_mutex_);
    stamp_publication(fd);
    sysfs_fds_[fd] = path;
  }

  std::string lookup_sysfs(int fd) {
    std::lock_guard lock(fd_mutex_);
    auto it = sysfs_fds_.find(fd);
    return (it != sysfs_fds_.end()) ? it->second : std::string{};
  }

  struct SyncobjFence {
    mutable std::atomic<bool> signaled{false};
    std::atomic<bool> failed{false};
    // Merged sync files retain immutable snapshots of the original fences.
    std::vector<std::shared_ptr<SyncobjFence>> dependencies;
    bool is_signaled() const {
      if (signaled.load(std::memory_order_acquire)) {
        return true;
      }
      // Merges and timeline transfers form a DAG. Visit each payload once,
      // without recursive calls or repeated walks through shared predecessors.
      std::vector<const SyncobjFence *> pending{this};
      std::unordered_set<const SyncobjFence *> visited;
      while (!pending.empty()) {
        const auto *fence = pending.back();
        pending.pop_back();
        if (fence->signaled.load(std::memory_order_acquire) || !visited.insert(fence).second) {
          continue;
        }
        if (fence->dependencies.empty()) {
          return false;
        }
        // Check the newly appended work before revisiting its predecessors.
        for (auto it = fence->dependencies.rbegin(); it != fence->dependencies.rend(); ++it) {
          pending.push_back(it->get());
        }
      }
      // Successful completion is permanent; subsequent queries need not revisit
      // an immutable subtree whose leaves have all completed successfully.
      for (const auto *fence : visited) {
        fence->signaled.store(true, std::memory_order_release);
      }
      return true;
    }
    bool is_failed() const {
      std::vector<const SyncobjFence *> pending{this};
      std::unordered_set<const SyncobjFence *> visited;
      while (!pending.empty()) {
        const auto *fence = pending.back();
        pending.pop_back();
        if (fence->signaled.load(std::memory_order_acquire) || !visited.insert(fence).second) {
          continue;
        }
        if (fence->failed.load(std::memory_order_acquire)) {
          return true;
        }
        for (const auto &dependency : fence->dependencies) {
          pending.push_back(dependency.get());
        }
      }
      return false;
    }
  };

  struct SyncobjEntry {
    bool has_fence = false;
    bool signaled = false;
    uint64_t submitted_point = 0;
    uint64_t signaled_point = 0;
    std::shared_ptr<SyncobjFence> binary_fence;
    std::map<uint64_t, std::shared_ptr<SyncobjFence>> timeline_fences;
  };

  /// Private backing descriptors move when application dup2/dup3 replaces their
  /// numbers. All uses share the relocation lock, including asynchronous writes.
  class PrivateDrmFd {
  public:
    PrivateDrmFd() = default;
    PrivateDrmFd(const PrivateDrmFd &) = delete;
    PrivateDrmFd &operator=(const PrivateDrmFd &) = delete;

    static void reset_lock_after_fork() { new (&mutex_) std::mutex(); }

    struct PrimeSource {
      uint32_t gpu_id = 0;
      struct stat st {};
      std::optional<FileIdentity> identity;
      int access_mode = -1;
      int policy = 0;
      uint32_t flags = 0;
    };

    static std::shared_ptr<PrivateDrmFd> duplicate(int source, PrimeSource *prime = nullptr) {
      auto result = std::make_shared<PrivateDrmFd>();
      std::lock_guard lock(mutex_);
      int fd = duplicate_backing(source);
      if (fd < 0) {
        return {};
      }
      if (prime) {
        // Inspect the captured file. A stream can release the public
        // number even under the lifecycle lock.
#ifdef RJ_INTERPOSER_TEST_HOOKS
        test_fd_operation(source);
#endif
        prime->identity = file_identity(fd);
        prime->access_mode = rocjitsu::fcntl_memory_backing(fd, F_GETFL, 0);
        prime->policy = rocjitsu::get_memory_backing_alloc_flags(fd, &prime->flags, &prime->gpu_id);
        if (!prime->identity || prime->access_mode < 0 || prime->policy < 0 ||
            rocjitsu::stat_memory_backing(fd, &prime->st) != 0 || !S_ISREG(prime->st.st_mode)) {
          real().close(fd);
          return {};
        }
        prime->access_mode &= O_ACCMODE;
        if (prime->access_mode != O_RDWR) {
          // The public access mode does not restrict the GPU mapping.
          const int writable = rocjitsu::make_prime_writable(fd, prime->flags, prime->gpu_id);
          if (writable < 0) {
            return {};
          }
          fd = writable;
        }
      }
      result->fd_ = fd;
      ctx.private_drm_fds_.emplace(fd, result.get());
      return result;
    }

    ~PrivateDrmFd() {
      std::lock_guard lock(mutex_);
      if (fd_ < 0) {
        return;
      }
      ctx.private_drm_fds_.erase(fd_);
      real().close(fd_);
    }

    template <typename F> auto use(F &&operation) const -> std::invoke_result_t<F, int> {
      std::lock_guard lock(mutex_);
      return operation(fd_);
    }

    static bool owns(int fd) {
      std::lock_guard lock(mutex_);
      return ctx.private_drm_fds_.contains(fd);
    }

    static bool reserve_dup(int source, int target, rocjitsu::PrivateKfdFd::Replacement &pending,
                            bool *retry = nullptr) {
      DeferredSignals signals;
      signals.block();
      std::unique_lock lock(mutex_);
      // Share the mask through both registry acquisitions and the
      // list edit. A wait can unmask after this cleanup is armed.
      bool reserved = false;
      auto unlock = [&] { lock.unlock(); };
      rocjitsu::with_native_cleanup(unlock, [&] {
        if (ctx.private_drm_fds_.contains(source)) {
          errno = EBADF;
          return;
        }
        reserved = pending.reserve(source, ctx.private_drm_fds_.contains(target) ? -1 : target,
                                   &signals, retry);
      });
      signals.restore();
      return reserved;
    }

    template <typename F> static int replace(int target, F &&operation) {
      std::unique_lock lock(mutex_);
      const auto it = ctx.private_drm_fds_.find(target);
      if (it == ctx.private_drm_fds_.end()) {
        return rocjitsu::finish_redirect([&] { return operation(-1); },
                                         [&](int) { lock.unlock(); });
      }
      const int relocated = duplicate_backing(target);
      if (relocated < 0) {
        return -1;
      }
      auto *owner = it->second;
      return rocjitsu::finish_redirect([&] { return operation(relocated); },
                                       [&](int result) {
                                         if (result < 0) {
                                           const int error = errno;
                                           real().close(relocated);
                                           errno = error;
                                         } else {
                                           auto node = ctx.private_drm_fds_.extract(target);
                                           node.key() = relocated;
                                           ctx.private_drm_fds_.insert(std::move(node));
                                           owner->fd_ = relocated;
                                         }
                                         lock.unlock();
                                       });
    }

    // A high reservation can put the preferred range beyond RLIMIT_NOFILE.
    // In that case protect vacant reserved slots and try the lower holes.
  private:
    static int duplicate_backing(int source) {
      int fd = rocjitsu::PrivateKfdFd::duplicate(source, SimulatedKfd::kBackingFdMin);
      if (fd < 0 && (errno == EINVAL || errno == EMFILE)) {
        fd = rocjitsu::PrivateKfdFd::allocate([&] {
          return real().fcntl(source, F_DUPFD_CLOEXEC, rocjitsu::PrivateKfdFd::kFirstPrivate);
        });
      }
      return fd;
    }

    int fd_ = -1;
    static inline std::mutex mutex_;
  };

  struct SyncFile {
    std::shared_ptr<SyncobjFence> fence;
    std::shared_ptr<PrivateDrmFd> event_fd;
    bool notified = false;
    void refresh() {
      if (notified || !fence || (!fence->is_signaled() && !fence->is_failed())) {
        return;
      }
      uint64_t value = 1;
      if (event_fd->use([&](int fd) { return syscall(SYS_write, fd, &value, sizeof(value)); }) ==
          sizeof(value)) {
        notified = true;
      }
    }
  };

  /// @brief Move-only operational reference to the backend serving a DRM file.
  /// @details Distinct from a plain shared_ptr, which only prevents deallocation:
  /// a GuestKfd whose last KFD reference is dropped clears readiness and its
  /// synthetic mappings while the object still exists, and a RemoteDriver's RPC
  /// connection is closed on its last reference. A DRM file outlives neither, so it
  /// holds an actual open reference for its whole life. Releasing a LOCAL lease
  /// routes through release_local_open(), the same path a KFD close takes, which is
  /// what lets a final DRM close complete a pending process-exit shutdown.
  class DrmBackendLease {
  public:
    DrmBackendLease() : context_(nullptr) {}
    DrmBackendLease(InterposerContext *context, std::shared_ptr<LinuxKfd> local)
        : context_(context), local_(std::move(local)) {}
    DrmBackendLease(InterposerContext *context, std::shared_ptr<RemoteDriver> remote)
        : context_(context), remote_(std::move(remote)) {}

    DrmBackendLease(DrmBackendLease &&other) noexcept : context_(nullptr) {
      *this = std::move(other);
    }
    DrmBackendLease &operator=(DrmBackendLease &&other) noexcept {
      if (this != &other) {
        release();
        context_ = std::exchange(other.context_, nullptr);
        local_ = std::move(other.local_);
        other.local_.reset();
        remote_ = std::move(other.remote_);
        other.remote_.reset();
      }
      return *this;
    }
    DrmBackendLease(const DrmBackendLease &) = delete;
    DrmBackendLease &operator=(const DrmBackendLease &) = delete;
    ~DrmBackendLease() { release(); }

    /// @brief The leased local driver, or null when this lease is remote/absent.
    /// @details This is the file's ROUTING AUTHORITY, not merely a lifetime pin.
    /// The lease is an OPERATIONAL reference -- it keeps the backend open, not just
    /// allocated -- and it is fixed for the file's whole life. Routing through it
    /// means a file's GEM/VM work always reaches the backend that owns its page
    /// table, decided once at creation, instead of being re-derived on each call
    /// from a published pointer that teardown can change underneath it.
    [[nodiscard]] const std::shared_ptr<LinuxKfd> &local() const { return local_; }
    /// @brief The leased remote driver, or null when this lease is local/absent.
    [[nodiscard]] const std::shared_ptr<RemoteDriver> &remote() const { return remote_; }
    [[nodiscard]] bool is_remote() const { return remote_ != nullptr; }
    explicit operator bool() const { return local_ != nullptr || remote_ != nullptr; }

    /// @brief Drop the reference. MUST NOT run with an interposer lock held: the
    /// local path takes init_mutex_ and can complete a pending teardown.
    int release(const DeferCancellation *guard = nullptr) {
      if (!context_) {
        return 0;
      }
      auto *context = std::exchange(context_, nullptr);
      const bool was_remote = remote_ != nullptr;
      local_.reset();
      remote_.reset();
      if (was_remote) {
        return context->release_remote_open(guard);
      }
      return context->release_local_open();
    }

  private:
    InterposerContext *context_;
    std::shared_ptr<LinuxKfd> local_;
    std::shared_ptr<RemoteDriver> remote_;
  };

  /// @brief Take an operational lease on whichever backend serves @p render_minor.
  /// @details The retain and the shutdown decision both run under init_mutex_ (local)
  /// or remote_mutex_ (remote), so a finalizer cannot retire the backend between the
  /// "who handles this node?" question and the reference that answers it.
  /// @returns An engaged lease, or a disengaged one if no backend can serve it.
  DrmBackendLease acquire_drm_backend_lease(uint32_t render_minor) {
    {
      std::lock_guard lock(init_mutex_);
      auto drv = driver();
      if (drv && drv->handles_drm_render_minor(render_minor) && drv->retain_local_open()) {
        return DrmBackendLease(this, std::move(drv));
      }
    }
    {
      std::lock_guard lock(remote_mutex_);
      // Through the accessor, not the field: publish_mutex_ is the innermost lock
      // and every other reader goes this way, so a raw read here would be the one
      // access a reviewer has to re-derive the safety of.
      if (auto active_remote = remote();
          active_remote && active_remote->handles_drm_render_minor(render_minor)) {
        remote_open_refs_.fetch_add(1, std::memory_order_acq_rel);
        return DrmBackendLease(this, std::move(active_remote));
      }
    }
    return {};
  }

  struct DrmFileState {
    std::optional<FileIdentity> identity;
    uint64_t id = 0;
    uint32_t render_minor = 128;
    /// @brief Operational reference to the backend this DRM file belongs to.
    /// @details A synthetic render fd owns GEM mappings whose teardown
    /// (reap_gem_for_drm_file -> gem_va_unmap) must reach the driver that installed
    /// the page-table entries, and DRM ioctls served from this file need that
    /// backend to still be OPEN, not merely allocated. The lease therefore holds a
    /// real open reference -- the SAME one a KFD descriptor holds -- so DRM files
    /// and KFD fds are counted by one mechanism and the shutdown policy needs no
    /// DRM-specific bookkeeping.
    DrmBackendLease backend_lease;
    // Guarded by InterposerContext::fd_mutex_. Reservations and tracked fds both
    // contribute one reference, so the state and its namespaces remain live while
    // an ioctl or duplication operation holds a token.
    size_t open_fds = 0;
    uint32_t next_syncobj_handle = 1;
    std::unordered_map<uint32_t, std::shared_ptr<SyncobjEntry>> syncobj_entries;
    // Timeline activity on one DRM file must not wake waiters belonging to every
    // other open DRM file in the process. Waiters sleep on this generation with
    // futex(2), which preserves EINTR instead of transparently restarting after a
    // signal as std::condition_variable does.
    std::atomic<uint32_t> syncobj_generation{0};
    bool imported_sync_fence = false; // Wait on the cross-file notification generation.
    uint32_t next_context_id = 1;
    std::unordered_set<uint32_t> contexts;
    bool vmid_reserved = false;
    std::mutex submission_mutex;
    /// Submission identity and retained fences for one context/engine/ring namespace.
    struct Pm4Queue {
      uint64_t key = 0;           ///< SimulatedKfd queue identity, retained until release.
      uint64_t next_sequence = 1; ///< CS sequence local to this namespace.
      std::map<uint64_t, std::shared_ptr<SyncobjFence>> fences; ///< Bounded WAIT_CS history.
    };
    std::unordered_map<uint64_t, Pm4Queue> pm4_queues; ///< Context/engine/ring namespaces.
  };

  using DrmFileToken = std::shared_ptr<DrmFileState>;

  /// @brief Serialize KFD and DRM tracking with the corresponding kernel fd operations.
  /// @details The lock may cover only metadata operations and calls through the
  /// real-libc passthrough table. Backend teardown, RPC, GEM cleanup, and any
  /// interposed libc entry point must run after this lock is released.
  ///
  /// LOCK ORDER: init_mutex_ must NEVER be acquired while this lock is held. The
  /// reverse edge exists and cannot be removed -- driver code runs under init_mutex_
  /// (open_local, release_local_open) and can reach the interposed close() hook,
  /// which takes this lock for every descriptor -- so acquiring them in this order
  /// anywhere would close an ABBA cycle between a dup and a close. That is why the
  /// dup paths reserve their backend, which takes init_mutex_, BEFORE this scope.
  std::unique_lock<std::mutex> lock_fd_lifecycle() { return std::unique_lock(fd_lifecycle_mutex_); }

  // On kernels without F_DUPFD_QUERY, fdinfo resolves the current file
  // in its numbered slot on each read from offset zero. Reserve that slot
  // and its reader before publication, so identity checks work at EMFILE.
  // PrivateDrmFd::use serializes probes with each other and with replacement.
  struct EventFdProbe {
    rocjitsu::PrivateKfdFd slot;
    rocjitsu::PrivateKfdFd info;

    int read_id(int fd) const {
      if (real().dup3(fd, slot.get(), O_CLOEXEC) < 0) {
        return -1;
      }
      char buffer[512];
      const auto n = pread(info.get(), buffer, sizeof(buffer), 0);
      if (n < 0) {
        return -1;
      }
      const std::string_view text(buffer, static_cast<size_t>(n));
      constexpr std::string_view field = "\neventfd-id: ";
      const auto pos = text.find(field);
      if (pos == std::string_view::npos) {
        errno = ENOTTY;
        return -1;
      }
      int id = -1;
      const auto result = std::from_chars(buffer + pos + field.size(), buffer + n, id);
      if (result.ec != std::errc{} || id < 0) {
        errno = EIO;
        return -1;
      }
      return id;
    }

    static int is_eventfd(int fd) {
      const auto link = "/proc/self/fd/" + std::to_string(fd);
      char name[32];
      const auto length = real().readlink_fn(link.c_str(), name, sizeof(name));
      if (length < 0) {
        if (errno == ENOENT) {
          errno = EBADF;
        }
        return -1;
      }
      return std::string_view(name, static_cast<size_t>(length)) == "anon_inode:[eventfd]";
    }

    // A lowered RLIMIT_NOFILE can put the reserved slot out of dup3's
    // range even though existing eventfds remain usable. Compare without
    // allocating an fd or changing the event counter or file status flags.
    // F_GETLK sees an OFD lock even through an alias. F_OFD_GETLK sees
    // that lock only through a different open file description.
    static int compare_at_limit(int ref, int fd) {
      struct flock byte {};
      byte.l_type = F_WRLCK;
      byte.l_whence = SEEK_SET;
      byte.l_start = (off_t{1} << 62) + getpid();
      byte.l_len = 1;
      auto probe = byte;
      if (real().fcntl(ref, F_GETLK, &probe) < 0) {
        return -1;
      }
      if (probe.l_type != F_UNLCK) {
        errno = EBUSY; // Do not replace an existing lock.
        return -1;
      }
      if (real().fcntl(ref, F_OFD_SETLK, &byte) < 0) {
        return -1;
      }
      probe = byte;
      int same = real().fcntl(fd, F_GETLK, &probe);
      if (same == 0 && probe.l_type == F_WRLCK && probe.l_pid == -1) {
        probe = byte;
        if (real().fcntl(fd, F_OFD_GETLK, &probe) < 0) {
          same = -1;
        } else {
          same = probe.l_type == F_UNLCK;
        }
      }
      const int saved = errno;
      byte.l_type = F_UNLCK;
      if (real().fcntl(ref, F_OFD_SETLK, &byte) < 0) {
        return -1;
      }
      errno = saved;
      return same;
    }

    static bool probe_unavailable(int error) {
      // A pending stream close may exclude all unbounded fd creation
      // even with spare slots. Compare existing aliases without opening.
      return error == EMFILE || error == ENFILE || error == EBUSY;
    }

    int compare(int ref, int fd) {
      DeferCancellation guard;
      if (fd == slot.get() || fd == info.get()) {
        return 0;
      }
      // Duplicating and dropping a recycled regular file could clear
      // the process's POSIX record locks.
      if (const int event = is_eventfd(fd); event <= 0) {
        return event;
      }
      if (slot.get() < 0 || info.get() < 0) {
        // A fixed dup onto either private number disarms the old owner.
        info = {};
        if (slot.ensure([] { return real().openat(AT_FDCWD, "/dev/null", O_RDONLY | O_CLOEXEC); }) <
            0) {
          return probe_unavailable(errno) ? compare_at_limit(ref, fd) : -1;
        }
        const auto path = "/proc/self/fdinfo/" + std::to_string(slot.get());
        if (info.ensure(
                [&] { return real().openat(AT_FDCWD, path.c_str(), O_RDONLY | O_CLOEXEC); }) < 0) {
          const int error = errno;
          slot = {};
          errno = error;
          return probe_unavailable(error) ? compare_at_limit(ref, fd) : -1;
        }
      }
      const int expected = read_id(ref);
      if (expected < 0 && errno == EBADF) {
        rlimit limit{};
        if (getrlimit(RLIMIT_NOFILE, &limit) == 0 &&
            static_cast<rlim_t>(slot.get()) >= limit.rlim_cur) {
          return compare_at_limit(ref, fd);
        }
      }
      const int current = expected >= 0 ? read_id(fd) : -1;
      const int error = errno;
      // Don't keep an application file alive between probes.
      if (real().dup3(info.get(), slot.get(), O_CLOEXEC) < 0) {
        const int restore_error = errno;
        slot = {};
        info = {};
        errno = restore_error;
        return -1;
      }
      errno = error;
      if (expected < 0 || (current < 0 && error != ENOTTY)) {
        return -1;
      }
      return current == expected ? 1 : 0;
    }
  };

  // Hold the lifecycle and fd locks. A sync file can outlive the backend.
  void release_unused_event_probe() {
    if (!local_event_ && kfd_fds_.empty() && sync_file_fds_.empty()) {
      event_probe_.reset();
    }
  }

  // Eventfds share an anonymous inode. Compare the open file descriptions
  // against a private reference shared by every duplicate of this file.
  int same_eventfd(const PrivateDrmFd &event, int fd) {
    return event.use([&](int ref) {
      const int result = real().fcntl(ref, kDupfdQuery, fd);
      if (result >= 0 || errno != EINVAL) {
        return result;
      }
      if (!event_probe_) {
        event_probe_.emplace();
      }
      return event_probe_->compare(ref, fd);
    });
  }

  // Prepare the shared identity before publication so fixed duplicates
  // can inherit or compare it without allocating a descriptor or watch.
  std::optional<KfdFd> prepare_kfd(int fd, KfdBackend backend, bool simulated) {
    if (!simulated && backend == KfdBackend::Local) {
      if (auto id = file_identity(fd)) {
        return KfdFd{backend, {}, id};
      }
      return std::nullopt;
    }
    auto event = simulated ? local_event_ : nullptr;
    if (event) {
      const int same = same_eventfd(*event, fd);
      if (same < 0) {
        return std::nullopt;
      }
      if (same == 0) {
        event.reset(); // The simulator had to recreate its private backing.
      }
    }
    if (!event) {
      event = PrivateDrmFd::duplicate(fd);
      if (!event) {
        return std::nullopt;
      }
      const int same = same_eventfd(*event, fd);
      if (same <= 0) {
        const int error = same < 0 ? errno : EBADF;
        event.reset();
        errno = error;
        return std::nullopt;
      }
      if (simulated) {
        local_event_ = event;
      }
    }
    return KfdFd{backend, std::move(event), {}};
  }

  // A failed identity probe does not establish that an fd is ordinary.
  // Refuse dispatch and duplication until the kernel can identify it.
  const KfdFd *kfd_file_locked(int fd, int *error = nullptr) {
    const auto it = kfd_fds_.find(fd);
    if (it == kfd_fds_.end()) {
      return nullptr;
    }
    return matches_kfd(it->second, fd, error) ? &it->second : nullptr;
  }

  bool matches_kfd(const KfdFd &entry, int fd, int *error = nullptr) {
    const int saved = errno;
    int same;
    if (entry.event) {
      same = same_eventfd(*entry.event, fd);
    } else {
      const auto current = file_identity(fd);
      same = current ? current == entry.guest : -1;
    }
    if (same < 0 && error) {
      *error = errno;
    }
    errno = saved;
    return same > 0;
  }

  /// @brief What a final DRM-file release still owes, handed back to the caller.
  /// @details The GEM entries must be reaped while the backend is STILL open, and
  /// the lease must then be released with no interposer lock held (its local path
  /// takes init_mutex_ and can complete a pending teardown). Returning both makes
  /// that order structural instead of something each of the four release sites has
  /// to reproduce: reap `file_id`, then explicitly release `lease`.
  struct DrmFinalRelease {
    std::optional<uint64_t> file_id;
    DrmBackendLease lease;
    std::unordered_map<uint64_t, DrmFileState::Pm4Queue> queues;
  };

  struct DisplacedFd {
    DrmFinalRelease drm;
    std::optional<KfdBackend> kfd;
  };

  struct StreamRelease;
  struct PendingClose {
    InterposerContext &ctx;
    int fd;
    std::optional<FileIdentity> identity;
    uint64_t serial;
    StreamRelease *recipient;
    bool success = false;
    pthread_t caller = pthread_self();
    PendingClose *next = nullptr;
  };

  // Closing a pipe reader's maps must also work while a fork handler
  // holds allocator locks. Link the stack records under closing_mutex_.
  PendingClose *&pending_close(int fd) {
    auto **link = &closing_fds_[static_cast<unsigned>(fd) % closing_fds_.size()];
    while (*link && (*link)->fd != fd) {
      link = &(*link)->next;
    }
    return *link;
  }

  bool closing(int fd, bool *recursive = nullptr, bool routed_only = false) {
    std::lock_guard lock(closing_mutex_);
    auto &pending = pending_close(fd);
    if (!pending || (routed_only && !pending->recipient)) {
      return false;
    }
    const int saved = errno;
    const auto current = file_identity(fd);
    const bool detached =
        current ? pending->identity && pending->identity != current : errno == EBADF;
    errno = saved;
    if (detached) {
      pending = pending->next;
      fd_closed_.notify_all();
    }
    if (!detached && recursive && pthread_equal(pending->caller, pthread_self())) {
      *recursive = true;
    }
    return !detached;
  }

  bool wait_for_fds(std::unique_lock<std::mutex> &lock, int target, int source = -1,
                    const DeferCancellation *guard = nullptr, DeferredSignals *signals = nullptr,
                    std::optional<rocjitsu::PrivateKfdFd::Mode> *mode = nullptr) {
    for (;;) {
      bool recursive = false;
      // A fresh duplicate may race an ordinary close. On a routed
      // source, wait until Linux can no longer copy the unpublished file.
      const bool closing_slot = (target >= 0 && closing(target, &recursive)) ||
                                (source >= 0 && closing(source, &recursive, target < 0));
      if (recursive) {
        return false;
      }
      if (guard) {
        // Numeric close must reject a busy owner even if the target
        // is reserved. Retry a contended registry outside lifecycle.
        bool retry = false;
        *mode = rocjitsu::PrivateKfdFd::mode_of(target, &retry);
        if (retry) {
          lock.unlock();
          guard->allow(
              *signals,
              [] {
                pthread_testcancel();
                return 0;
              },
              [] {});
          lock.lock();
          continue;
        }
        if (*mode == rocjitsu::PrivateKfdFd::Mode::Busy) {
          return false;
        }
      }
      if (!closing_slot && !rocjitsu::PrivateKfdFd::Replacement::blocks(target, source)) {
        return true;
      }
      // A seccomp trap can close or redirect a file reserved by the
      // interrupted syscall. Waiting for our own publication deadlocks.
      if (rocjitsu::PrivateKfdFd::Replacement::blocks(target, source, true)) {
        return false;
      }
      if (signals) {
        rocjitsu::PrivateKfdFd::Replacement::await_change(target, source, closing_slot, lock,
                                                          *signals, guard);
        continue;
      }
      const auto wait = [&] {
        // Linux can detach the slot without waking us until flush returns.
        if (closing_slot) {
          fd_closed_.wait_for(lock, std::chrono::milliseconds(10));
        } else {
          // Older libstdc++ treats condition_variable::wait as noexcept.
          // A signal handler calling pthread_exit must unwind through the
          // native wait to our lock-release cleanup below.
          pthread_cond_wait(fd_closed_.native_handle(), lock.mutex()->native_handle());
        }
        return 0;
      };
      {
        // A signal handler can call pthread_exit even with cancellation
        // masked. The condition wait reacquires the mutex on its way out.
        pthread_cleanup_push(
            +[](void *arg) { static_cast<std::unique_lock<std::mutex> *>(arg)->unlock(); }, &lock);
        wait();
        pthread_cleanup_pop(0);
      }
    }
  }

  // Linux installs the new file before flushing the displaced one. A reader
  // of that slot must wait for publication; readers of the source need not.
  [[nodiscard]] bool wait_for_route(std::unique_lock<std::mutex> &lock, int fd) {
    if (rocjitsu::PrivateKfdFd::Replacement::blocks(-1, fd)) {
      DeferCancellation guard;
#ifdef RJ_INTERPOSER_TEST_HOOKS
      test_fd_operation(fd);
#endif
      return wait_for_fds(lock, -1, fd);
    }
    return true;
  }

  struct SourceHistory;

  // Same-inode replacements can still change access mode or install
  // another event. Keep observations independent: e.g. O_PATH on an
  // eventfd changes the access bits but does not support OFD locks.
  struct PrivateFile {
    int access = -1;
    int event = -1;
    int alias = -1;

    static PrivateFile observe(int fd, int ref) {
      const int flags = real().fcntl(fd, F_GETFL);
      PrivateFile file;
      if (flags >= 0) {
        file.access = flags & (O_ACCMODE | O_PATH);
      }
      file.event = EventFdProbe::is_eventfd(fd);
      if (file.event == 1 && file.access != O_PATH) {
        if (fd == ref) {
          file.alias = 1;
        } else if (EventFdProbe::is_eventfd(ref) == 1) {
          file.alias = EventFdProbe::compare_at_limit(fd, ref);
        }
      }
      return file;
    }

    bool differs(const PrivateFile &other) const {
      auto changed = [](int a, int b) { return a >= 0 && b >= 0 && a != b; };
      return changed(access, other.access) || changed(event, other.event) ||
             changed(alias, other.alias);
    }
  };

  template <typename F> std::optional<int> replace_managed_backing(int target, const F &invoke) {
    if (auto active = driver()) {
      if (auto *sim = execution_simulator(active.get());
          sim && rocjitsu::PrivateKfdFd::managed(target)) {
        std::optional<int> result;
        auto abandon = [&] { active.reset(); };
        rocjitsu::with_exit_cleanup(abandon,
                                    [&] { result = sim->replace_backing_fd(target, invoke); });
        return result;
      }
    }
    return std::nullopt;
  }

  template <typename Duplicate>
  int replace_fd(int source, int target, std::unique_lock<std::mutex> &lock, Duplicate invoke,
                 rocjitsu::PrivateKfdFd::Replacement &pending, SourceHistory &watch,
                 uint64_t &before) {
    // Relocation must not make a vacant source valid.
    if (rocjitsu::descriptor_absent(source)) {
      return -1;
    }
    // Even a pinned, locked replacement is visible to unlocked stat
    // readers before target publication.
    // A native stream can publish under closing_mutex_ even while
    // lifecycle is locked. Include reopens during the target check.
    if (pending.unlocked()) {
      before = fd_serial_.load();
    }
    watch_source(watch, source, target);
#ifdef RJ_INTERPOSER_TEST_HOOKS
    if (auto hook = std::exchange(locked_dup_hook, nullptr)) {
      hook(source);
    }
#endif
    if (!pending.unlocked()) {
      if (rocjitsu::descriptor_absent(source)) {
        return -1;
      }
      if (auto result =
              replace_managed_backing(target, [&](int ref) { return invoke(false, ref); })) {
        return *result;
      }
      return PrivateDrmFd::replace(target, [&](int reference) {
        auto swap = [&](int moved) {
          const int result = invoke(false, moved >= 0 ? moved : reference);
#ifdef RJ_INTERPOSER_TEST_HOOKS
          if (result >= 0 && target < rocjitsu::PrivateKfdFd::kFirstPrivate)
            test_fd_operation(target);
#endif
          return result;
        };
        return rocjitsu::PrivateKfdFd::replace(target, swap, source);
      });
    }
    // Interposed closes and replacements wait for this pair. Libc can
    // still free either slot and another open can publish on that number.
    lock.unlock();
#ifdef RJ_INTERPOSER_TEST_HOOKS
    test_fd_operation(target);
#endif
    const int result = invoke(true);
    const int error = errno;
    pending.returned();
#ifdef RJ_INTERPOSER_TEST_HOOKS
    test_fd_operation(target);
#endif
    lock.lock();
    errno = error;
    return result;
  }

  void finish_replacement(rocjitsu::PrivateKfdFd::Replacement &pending, bool installed = false) {
    if (pending.finish(installed)) {
      fd_closed_.notify_all();
    }
  }

  // Allocation of a fresh fd proves that Linux has already detached the
  // previous file. Its close may still be waiting on a flush or SO_LINGER.
  // That close must neither block nor clear a later close of the same number.
  bool retire_close(int fd, uint64_t before = UINT64_MAX) {
    std::lock_guard lock(closing_mutex_);
    auto &pending = pending_close(fd);
    if (!pending) {
      return true;
    }
    if (pending->serial > before) {
      return false;
    }
    pending = pending->next;
    fd_closed_.notify_all();
    return true;
  }

  /// Serialize only competing closes and fixed replacements during the wait.
  /// Native close is cancellable for close(), never for a dup's private pin.
  int close_unlocked(int fd, std::unique_lock<std::mutex> &lock,
                     const DeferCancellation *guard = nullptr,
                     std::shared_ptr<LinuxKfd> driver = {}, DeferredSignals *signals = nullptr,
                     StreamRelease *recipient = nullptr) {
    const int saved = errno;
    PendingClose pending{*this, fd, file_identity(fd), ++fd_serial_, recipient};
    errno = saved;
    {
      std::lock_guard closing_lock(closing_mutex_);
      auto &slot = pending_close(fd);
      if (slot) {
        pending.next = slot->next;
      }
      slot = &pending;
    }
    lock.unlock();
    return close_pending(pending, guard, driver, signals);
  }

  // Another close in the bucket can relink pending.next during the
  // syscall. Keep that mutable record outside the native jump frame.
  int close_pending(PendingClose &pending, const DeferCancellation *guard,
                    std::shared_ptr<LinuxKfd> &driver, DeferredSignals *signals) {
    const int fd = pending.fd;
    const auto finish = +[](void *arg) {
      const int error = errno;
      auto &p = *static_cast<PendingClose *>(arg);
      DeferCancellation release;
      if (p.recipient) {
        p.ctx.finish_numeric_close(p.fd, *p.recipient, p.success);
      }
      p.ctx.retire_close(p.fd, p.serial);
      errno = error;
    };
    int result;
    pthread_cleanup_push(finish, &pending);
    // The last snapshot can join a VM thread. Drop it outside lifecycle
    // with retirement armed for the stack-backed bucket entry.
    driver.reset();
    if (guard && signals) {
      signals->restore();
    }
    auto detach = [&] {
#ifdef RJ_INTERPOSER_TEST_HOOKS
      test_fd_operation(fd);
#endif
      // Only unblock SIGSYS around the forwarded GPU close. A trap
      // may re-enter on an unrelated fd without taking our locks.
      return signals ? signals->forward([&] { return real().close(fd); }) : real().close(fd);
    };
    if (guard) {
      guard->restore();
    }
    result = fd < rocjitsu::PrivateKfdFd::kFirstPrivate
                 ? rocjitsu::PrivateKfdFd::close_stream(fd, detach)
                 : detach();
#ifdef RJ_INTERPOSER_TEST_HOOKS
    test_fd_operation(fd);
#endif
    if (guard) {
      pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, nullptr);
    }
    if (signals) {
      signals->block();
    }
    pending.success = result == 0;
    pthread_cleanup_pop(1);
    return result;
  }

  /// Keep the displaced socket alive through publication so its final close
  /// can linger without holding any fd lock. At EMFILE the native replacement
  /// can still succeed, but may have to linger inside the transaction.
  static int pin_socket_target(int source, int target, DeferredSignals &capture, bool &retry) {
    const int error = errno;
    int type;
    socklen_t size = sizeof(type);
    int pin = -1;
    if (real().getsockopt(target, SOL_SOCKET, SO_TYPE, &type, &size) == 0) {
      // Never take the DRM mutex while holding the private registry.
      // A moved owner already retains the socket, even with one hole.
      capture.block();
      if (!PrivateDrmFd::owns(target)) {
        pin = rocjitsu::PrivateKfdFd::change_private_pin(
            capture,
            [&] {
              if (rocjitsu::PrivateKfdFd::keeps_alias(target)) {
                return -1;
              }
              const int fd = rocjitsu::PrivateKfdFd::duplicate(target, 0);
              if (fd >= 0 && fd == source) {
                // Do not turn an invalid source into a valid alias.
                real().close(fd);
                return -1;
              }
              return fd;
            },
            retry);
      }
    }
    errno = error;
    return pin;
  }

  struct GemExport {
    std::optional<FileIdentity> identity;
    std::optional<uint32_t> flags;
    std::shared_ptr<GemObject> object;
  };

  // A number can change owners while Linux flushes the displaced file.
  // Keep each kind of source state with the identity that can transfer it.
  struct DupSource {
    std::optional<KfdFd> kfd;
    DrmFileToken drm;
    std::shared_ptr<SyncFile> sync;
    std::shared_ptr<GemExport> gem;

    bool tracked() const { return kfd || drm || sync || gem; }
  };

  bool matches_dup(const DupSource &file, int fd, int &error, bool installed = false) {
    if (installed) {
      int probe = 0;
      if (matches_dup(file, fd, probe)) {
        return true;
      }
      if (!probe || probe == EBADF) {
        return false;
      }
      // Failure before dup can abort it. After the swap we must
      // identify the installed file independently, including a source
      // or target published while the kernel was flushing.
      const auto event = file.kfd ? file.kfd->event : file.sync ? file.sync->event_fd : nullptr;
      if (event) {
        int same = EventFdProbe::is_eventfd(fd);
        if (same > 0) {
          same = event->use([&](int ref) { return EventFdProbe::compare_at_limit(ref, fd); });
        }
        if (same >= 0) {
          return same != 0;
        }
      } else {
        const auto identity = file.kfd   ? file.kfd->guest
                              : file.drm ? file.drm->identity
                                         : file.gem->identity;
        struct stat st {};
        if (real().fstat_fn(fd, &st) == 0) {
          return identity == FileIdentity{st.st_dev, st.st_ino};
        }
      }
      error = probe;
      return false;
    }
    if (file.kfd) {
      return matches_kfd(*file.kfd, fd, &error);
    }
    if (file.sync) {
      const int same = same_eventfd(*file.sync->event_fd, fd);
      if (same < 0) {
        error = errno;
      }
      return same > 0;
    }
    if (file.drm || file.gem) {
      const auto current = file_identity(fd);
      if (!current) {
        error = errno;
      }
      return current && current == (file.drm ? file.drm->identity : file.gem->identity);
    }
    return false;
  }

  // Return only the route whose backing matches the installed file. A
  // native close followed by an export can leave stale entries of another
  // kind at the same number. The caller counts any DRM reservation.
  DupSource dup_source_locked(int slot, int installed, int &error, bool swapped = false) {
    DupSource file;
    if (auto it = kfd_fds_.find(slot); it != kfd_fds_.end()) {
      file.kfd = it->second;
      if (matches_dup(file, installed, error, swapped)) {
        return file;
      }
      file.kfd.reset();
    }
    if (auto it = sync_file_fds_.find(slot); it != sync_file_fds_.end()) {
      file.sync = it->second;
      if (matches_dup(file, installed, error, swapped)) {
        return file;
      }
      file.sync.reset();
    }
    if (auto it = drm_fds_.find(slot); it != drm_fds_.end()) {
      file.drm = it->second;
      if (matches_dup(file, installed, error, swapped)) {
        return file;
      }
      file.drm.reset();
    }
    if (auto it = gem_exports_.find(slot); it != gem_exports_.end()) {
      file.gem = it->second;
      if (matches_dup(file, installed, error, swapped)) {
        return file;
      }
    }
    return {};
  }

  bool has_live_route(int fd, bool preserve_unknown = false) {
    std::lock_guard lock(fd_mutex_);
    int error = 0;
    return dup_source_locked(fd, fd, error, preserve_unknown).tracked() ||
           (preserve_unknown && error && error != EBADF);
  }

  DupSource dup_source(int fd, int &error, SourceHistory &watch) {
    std::lock_guard lock(fd_mutex_);
    auto file = dup_source_locked(fd, fd, error);
    // A native reopen may precede retirement of the old GPU file.
    // That reference belongs to its closer, never to this duplicate.
    watch.initial = file;
    watch.stale_source = !file.tracked() && (kfd_fds_.contains(fd) || drm_fds_.contains(fd));
    if (file.drm) {
      ++file.drm->open_fds;
    }
    return file;
  }

  // Linux can duplicate an intermediate occupant of a recycled source.
  // Share the displaced table reference between pending readers until
  // they reconcile their targets. The last reader releases it unlocked.
  struct RetiredSource {
    DupSource file;
    ~RetiredSource() {
      ctx.release_drm_file_reservation(file.drm);
      if (file.kfd) {
        ctx.release_backend(file.kfd->backend);
      }
    }
  };
  struct SourceHistory {
    int source = -1;
    int target = -1;
    uint64_t detached = 0;
    bool stale_source = false;
    // Shared only if a route exchange races a registered stream close.
    // closing_mutex_ protects the result through either thread's exit.
    std::shared_ptr<int> redirect;
    DupSource initial;
    // An allocator can copy another still-unpublished alias. Keep
    // that slot for handoff even if it is empty now. The flag follows
    // its current counted route only until the next table exchange.
    std::unordered_map<int, bool> indirect;
    void follow(int slot, bool live) {
      if (slot != source) {
        indirect[slot] |= live;
      }
    }

    bool take_route(int slot) {
      if (slot == source) {
        return !std::exchange(stale_source, false);
      }
      auto it = indirect.find(slot);
      return it != indirect.end() && std::exchange(it->second, false);
    }

    std::vector<std::shared_ptr<RetiredSource>> files;
    SourceHistory *next = nullptr;
  };

  void watch_source(SourceHistory &watch, int source, int target) {
    std::lock_guard lock(fd_mutex_);
    // A fixed redirect can itself close a live target. Only credit
    // a stream if its route had already detached before the swap.
    watch.detached = 0;
    if (drm_fds_.contains(target) || kfd_fds_.contains(target)) {
      std::lock_guard closing_lock(closing_mutex_);
      auto it = publications_.find(target);
      if (it != publications_.end() && it->second.closing) {
        watch.detached = it->second.closing->serial;
      }
    }
    if (watch.detached) {
      int error = 0;
      if (dup_source_locked(target, target, error, true).tracked() || (error && error != EBADF)) {
        watch.detached = 0;
      }
    }
    watch.target = target;
    watch.source = source;
    watch.next = pending_sources_;
    pending_sources_ = &watch;
  }

  // A reader may have copied the fresh alias before a stream closed
  // it, leaving no installed route to publish. Share the unused
  // reservation and intermediate files just like a displaced source.
  void handoff_fresh(const SourceHistory &watch, int fd, DupSource &file,
                     std::optional<KfdBackend> &reserved) {
    std::lock_guard lock(fd_mutex_);
    std::shared_ptr<RetiredSource> unused;
    for (auto *reader = pending_sources_; reader; reader = reader->next) {
      if (reader == &watch || (reader->source != fd && !reader->indirect.contains(fd))) {
        continue;
      }
      if (!unused && (reserved || file.drm || file.sync || file.gem)) {
        unused = std::make_shared<RetiredSource>();
        unused->file = std::exchange(file, {});
        reserved.reset();
      }
      if (unused) {
        reader->files.push_back(unused);
      }
      for (const auto &previous : watch.files) {
        if (std::find(reader->files.begin(), reader->files.end(), previous) ==
            reader->files.end()) {
          reader->files.push_back(previous);
        }
      }
      auto routed = [&](int slot) {
        return kfd_fds_.contains(slot) || drm_fds_.contains(slot) ||
               sync_file_fds_.contains(slot) || gem_exports_.contains(slot);
      };
      reader->follow(fd, routed(fd));
      reader->follow(watch.source, !watch.stale_source && routed(watch.source));
      for (auto [slot, live] : watch.indirect) {
        reader->follow(slot, live);
      }
    }
  }

  void finish_source(SourceHistory &watch, bool installed) {
    if (watch.source < 0) {
      return;
    }
    std::lock_guard lock(fd_mutex_);
    auto **link = &pending_sources_;
    while (*link != &watch) {
      link = &(*link)->next;
    }
    *link = watch.next;
    if (watch.redirect) {
      std::lock_guard closing_lock(closing_mutex_);
      if (installed) {
        *watch.redirect = watch.source;
      }
      watch.redirect.reset();
    }
    if (watch.initial.drm || !watch.files.empty() || !watch.indirect.empty() ||
        drm_fds_.contains(watch.source)) {
      ++retired_render_routes_;
    }
    watch.source = -1;
  }

  // Both locks held. Transfer the counted KFD and DRM references out
  // of the tables so replacement cannot tear down an installed file.
  void remember_source_locked(int fd) {
    std::shared_ptr<RetiredSource> retired;
    for (auto *w = pending_sources_; w; w = w->next) {
      if (!w->take_route(fd)) {
        continue;
      }
      if (!retired) {
        DupSource old;
        if (auto kfd = kfd_fds_.extract(fd); kfd) {
          old.kfd = std::move(kfd.mapped());
        }
        if (auto drm = drm_fds_.extract(fd); drm) {
          old.drm = std::move(drm.mapped());
          ++retired_render_routes_;
        }
        if (auto it = sync_file_fds_.find(fd); it != sync_file_fds_.end()) {
          old.sync = it->second;
        }
        if (auto it = gem_exports_.find(fd); it != gem_exports_.end()) {
          old.gem = it->second;
        }
        if (!old.tracked()) {
          continue;
        }
        retired = std::make_shared<RetiredSource>();
        retired->file = std::move(old);
      }
      w->files.push_back(retired);
    }
  }

  /// A fresh allocation can carry stale routes when libc bypasses close.
  /// Publish exactly one kind of state, including for GEM and sync exports.
  [[nodiscard]] DisplacedFd publish_route_locked(int fd, const DupSource &file,
                                                 bool duplicate = true, bool detached = true) {
    retire_close(fd);
    remember_source_locked(fd);
    sysfs_fds_.erase(fd);
    if (file.sync) {
      sync_file_fds_.insert_or_assign(fd, file.sync);
    } else if (sync_file_fds_.erase(fd)) {
      release_unused_event_probe();
    }
    if (file.gem) {
      gem_exports_.insert_or_assign(fd, file.gem);
    } else {
      gem_exports_.erase(fd);
    }
    DisplacedFd displaced{commit_drm_dup_locked(fd, file.drm), replace_kfd_locked(fd, file.kfd)};
    // Detachment and libc return are separate events. Any allocation
    // or retirement can overtake that return. Transfer the writeback
    // obligation before erasing the only record of its recipient.
    std::lock_guard closing_lock(closing_mutex_);
    auto it = publications_.find(fd);
    if (detached && it != publications_.end() && it->second.closing) {
      auto &closer = *it->second.closing;
      // Even a fresh allocation can overtake a fixed redirect. Vacancy
      // alone cannot tell which operation detached the GPU file.
      for (auto *w = pending_sources_; w; w = w->next) {
        if (w->target != fd || w->detached == closer.serial) {
          continue;
        }
        if (!w->redirect) {
          w->redirect = std::make_shared<int>(-1);
        }
        closer.redirect = w->redirect;
        break;
      }
      closer.displaced = std::exchange(displaced, {});
    }
    if (file.tracked() || duplicate) {
      publications_[fd] = {++fd_serial_, file.tracked()};
    } else if (it != publications_.end()) {
      publications_.erase(it);
    }
    return displaced;
  }

  [[nodiscard]] DisplacedFd publish_route(int fd, const DupSource &file, bool duplicate = true,
                                          bool detached = true) {
    std::lock_guard lock(fd_mutex_);
    return publish_route_locked(fd, file, duplicate, detached);
  }

  [[nodiscard]] DisplacedFd publish_fd(int fd, const std::optional<KfdFd> &kfd) {
    return publish_route(fd, {kfd, {}, {}, {}}, false);
  }

  // A publication during an unlocked dup can precede or follow the kernel
  // swap. An ordinary open can also erase the source stamp. Match the
  // retained state to the installed file even when both stamps disappeared.
  [[nodiscard]] DisplacedFd publish_dup(int source, int target, uint64_t before,
                                        std::unique_lock<std::mutex> &lifecycle,
                                        const SourceHistory &watch, DupSource &original,
                                        std::optional<KfdBackend> &reserved) {
    std::unique_lock lock(fd_mutex_);
    const auto target_stamp = publication(target);
    const bool new_target = target_stamp > before;
    const bool new_source = fd_serial_.load() > before && publication(source) > before;
    DupSource next;
    bool keep_original;
    {
      int error = 0;
      // Resolve new fences by their private eventfd before considering
      // inode equality. All eventfds share the same anonymous inode.
      if (new_target && (dup_source_locked(target, target, error, true).tracked() || error)) {
        return {};
      }
      keep_original = matches_dup(original, target, error, true);
      if (!keep_original && new_source) {
        next = dup_source_locked(source, target, error, true);
      }
      const auto history = [&](const SourceHistory &reader) {
        for (auto [slot, active] : reader.indirect) {
          if (!active) {
            continue;
          }
          auto live = dup_source_locked(slot, target, error, true);
          if (live.tracked()) {
            return live;
          }
        }
        for (auto it = reader.files.rbegin(); it != reader.files.rend(); ++it) {
          if (matches_dup((*it)->file, target, error, true)) {
            return (*it)->file;
          }
        }
        return DupSource{};
      };
      if (!keep_original && !next.tracked()) {
        next = history(watch);
      }
      // Linux can put a fresh alias into our vacated source before
      // its allocator knows the new number. Only a matching backing
      // in that allocator's retained sources can identify the file.
      if (!keep_original && !next.tracked()) {
        for (auto *w = pending_sources_; w; w = w->next) {
          if (w == &watch || w->target >= 0) {
            continue;
          }
          if (matches_dup(w->initial, target, error, true)) {
            next = w->initial;
          } else if (!w->stale_source) {
            next = dup_source_locked(w->source, target, error, true);
          }
          if (!next.tracked()) {
            next = history(*w);
          }
          if (next.tracked()) {
            break;
          }
        }
      }
      // A failed probe does not disprove the kernel's successful
      // duplication. Keep its reservation so the next lookup can retry.
      if (!next.tracked() && error && error != EBADF) {
        keep_original = original.tracked();
      }
    }

    const auto &file = keep_original ? original : next;
    std::optional<KfdBackend> extra;
    if (file.kfd && reserved != file.kfd->backend) {
      // A recycled source can require a different backend. Acquire
      // it outside both descriptor locks and revalidate before commit.
      lock.unlock();
      lifecycle.unlock();
#ifdef RJ_INTERPOSER_TEST_HOOKS
      test_fd_operation(target);
#endif
      {
        std::lock_guard init(init_mutex_);
        if (retain_backend(file.kfd->backend)) {
          extra = file.kfd->backend;
        }
      }
      lifecycle.lock();
      if (!extra) {
        return {};
      }
      lock.lock();
    }

    // A numeric close can claim a fresh GPU file before we know
    // its number, including during the retain above. An ordinary
    // duplicate need not wait for a flush of the same inode.
    bool recheck = extra.has_value();
    if (watch.target < 0 && before != UINT64_MAX) {
      while (!retire_close(target, before) && closing(target)) {
        // Leave its reservation linked without delaying an ordinary
        // allocation. The next fixed redirect still has to wait.
        if (!file.tracked()) {
          return {};
        }
        lock.unlock();
        fd_closed_.wait_for(lifecycle, std::chrono::milliseconds(10));
        lock.lock();
        recheck = true;
      }
    }
    if (file.tracked()) {
      // Pair the final check with stream_closed's ordinary fast path.
      // An earlier close is visible here. A later close waits for
      // lifecycle and sees the published route. Keep closing_mutex_
      // a leaf lock by publishing the slot instead of probing under it.
      publishing_fd_.store(target);
      int error = 0;
      // An old ordinary closer can erase its stamp during the retain.
      // Respect a newer live route, but commit a confirmed match when
      // the stamp alone disappeared.
      const bool changed = recheck && publication(target) != target_stamp;
      if ((changed && (dup_source_locked(target, target, error, true).tracked() || error)) ||
          (!matches_dup(file, target, error, true) && (changed || !error))) {
        publishing_fd_.store(-1);
        return {{}, extra};
      }
    }
    if (file.kfd && !extra) {
      reserved.reset();
    }
    if (!keep_original && file.drm) {
      ++file.drm->open_fds;
    }
    auto displaced = publish_route_locked(target, file);
    if (file.tracked()) {
      publishing_fd_.store(-1);
    }
    if (keep_original) {
      original.drm.reset();
    }
    return displaced;
  }

  struct GemMapping {
    uint64_t va_address = 0;
    uint64_t map_size = 0;
    bool operator==(const GemMapping &) const = default;
    /// @brief True if this VA interval intersects @p other. Half-open [va, va+size).
    /// map_size is already bounds-checked non-zero and non-overflowing in gem_map().
    [[nodiscard]] bool overlaps(const GemMapping &other) const {
      return va_address < other.va_address + other.map_size &&
             other.va_address < va_address + map_size;
    }
  };

  // The daemon must consume a whole RPC including the reply when the
  // caller abandons a render file. Allocate a job with the first VA.
  // Retirement moves the ranges and splices the jobs without allocating.
  struct RemoteUnmaps {
    uint64_t file;
    std::vector<GemMapping> ranges;
    std::shared_ptr<RemoteDriver> driver;
    sem_t done{};
    RemoteUnmaps() { sem_init(&done, 0, 0); }
    ~RemoteUnmaps() { sem_destroy(&done); }

    void run() {
      for (const auto &r : ranges) {
        driver->retire_gem_va(file, r.va_address, r.map_size);
      }
      sem_post(&done);
    }
  };
  using Unmaps = std::list<std::shared_ptr<RemoteUnmaps>>;

  // Start once alongside the connection monitor. Close never calls the
  // thread registry, which a fork handler may hold until close returns.
  class RemoteUnmapper {
  public:
    static std::shared_ptr<RemoteUnmapper> start() {
      pthread_attr_t attr;
      int error = pthread_attr_init(&attr);
      if (error) {
        errno = error;
        return {};
      }
      auto queue = std::make_shared<RemoteUnmapper>();
      auto *owned = new std::shared_ptr<RemoteUnmapper>(queue);
      auto run = +[](void *arg) -> void * {
        auto *owner = static_cast<std::shared_ptr<RemoteUnmapper> *>(arg);
        (*owner)->drain();
        delete owner;
        return nullptr;
      };
      pthread_t worker;
      error = pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
#ifdef RJ_INTERPOSER_TEST_HOOKS
      if (std::getenv("ROCJITSU_TEST_FAIL_UNMAPPER")) {
        error = EAGAIN;
      }
#endif
      if (!error) {
        error = pthread_create(&worker, &attr, run, owned);
      }
      pthread_attr_destroy(&attr);
      if (error) {
        delete owned;
        queue.reset();
        errno = error;
        return {};
      }
      return queue;
    }

    // Once published, both calls hold publish_mutex_. Stop after
    // draining earlier batches. Jobs reference only the old driver.
    void submit(Unmaps &jobs) {
      std::lock_guard lock(mutex_);
      pending_.splice(pending_.end(), jobs);
      ready_.notify_one();
    }
    void stop() {
      std::lock_guard lock(mutex_);
      stopped_ = true;
      ready_.notify_one();
    }

  private:
    void drain() {
      for (;;) {
        Unmaps jobs;
        {
          std::unique_lock lock(mutex_);
          ready_.wait(lock, [&] { return stopped_ || !pending_.empty(); });
          if (pending_.empty()) {
            return;
          }
          jobs.splice(jobs.end(), pending_);
        }
        for (const auto &job : jobs) {
          job->run();
        }
      }
    }

    std::mutex mutex_;
    std::condition_variable ready_;
    Unmaps pending_;
    bool stopped_ = false;
  };

  // The releases all pin the same daemon. Only the last one can
  // unpublish it. Include releases by shared source-history destructors.
  struct RemoteRetirement {
    std::shared_ptr<RemoteDriver> dead;
    Unmaps unmaps;
    int finish(DeferredSignals &signals, const DeferCancellation &guard, bool exiting) {
      if (dead) {
        // The daemon unmaps every remaining range in close_device().
        unmaps.clear();
        if (exiting) {
          abandon_remote(std::move(dead));
          return 0;
        }
        return guard.allow([&] { return dead->close(signals); },
                           [&] { abandon_remote(std::move(dead)); });
      }
      if (unmaps.empty()) {
        return 0;
      }
      auto last = unmaps.back();
      {
        std::lock_guard lock(ctx.publish_mutex_);
        if (ctx.remote_ != last->driver) {
          return 0; // A concurrent last close owns the remaining ranges.
        }
        ctx.unmapper_->submit(unmaps);
      }
      if (exiting) {
        return 0;
      }
      return guard.allow(
          signals,
          [&] {
            while (sem_wait(&last->done) && errno == EINTR) {
            }
            return 0;
          },
          [&] { last.reset(); });
    }
  };

  // Enter and return masked. Consume counted references first, then
  // restore the caller's mask for waits with native cleanup armed.
  template <typename Release>
  int retire_references(DeferredSignals &signals, const DeferCancellation &guard,
                        const Release &release, bool exiting = false) {
    RemoteRetirement remote;
    auto *previous = std::exchange(retirement_, &remote);
    const int rc = release();
    retirement_ = previous;
    const int result = remote.finish(signals, guard, exiting);
    return rc < 0 ? rc : result;
  }

  /// Finish teardown outside all locks, using only detached references.
  int reconcile_dup_target(DisplacedFd displaced, const DeferCancellation *guard = nullptr) {
    const int drm = complete_drm_release(std::move(displaced.drm), guard);
    const int kfd = displaced.kfd ? release_backend(*displaced.kfd, guard) : 0;
    return drm < 0 ? drm : kfd;
  }

  // Associate a pending close with one publication so a concurrent
  // allocation can transfer the detached file to its closer.
  struct StreamRelease {
    uint64_t serial = 0;
    bool exiting = false;
    std::shared_ptr<int> redirect;
    DisplacedFd displaced;
  };
  struct Publication {
    uint64_t serial;
    bool routed;
    bool stream_reused = false;
    StreamRelease *closing = nullptr;
  };
  uint64_t stamp_publication(int fd, bool routed = true) {
    std::lock_guard lock(closing_mutex_);
    auto serial = ++fd_serial_;
    publications_[fd] = {serial, routed};
    return serial;
  }

  void start_stream_release(int fd, uint64_t serial, StreamRelease &release) {
    if (!serial) {
      return;
    }
    with_deferred_signals([&] {
      std::lock_guard lock(closing_mutex_);
      auto it = publications_.find(fd);
      if (it != publications_.end() && it->second.serial == serial && it->second.routed &&
          !it->second.closing) {
        it->second.closing = &release;
        release.serial = serial;
      }
    });
  }

  // Leave the route installed through the native close. A trap can
  // prevent detachment, including by exiting before libc is entered.
  // On error or exit require evidence that the old file has gone.
  void finish_numeric_close(int fd, StreamRelease &release, bool success) {
    auto lifecycle = lock_fd_lifecycle();
    bool current;
    {
      std::lock_guard lock(closing_mutex_);
      auto it = publications_.find(fd);
      current = it != publications_.end() && it->second.serial == release.serial;
      if (it != publications_.end() && it->second.closing == &release) {
        it->second.closing = nullptr;
        current = true; // A native stream reopen may have advanced just the stamp.
      }
      release.redirect.reset();
    }
    if (current && (success || !has_live_route(fd, true))) {
      release.displaced = publish_route(fd, {}, false, false);
    }
  }

  int finish_stream_release(int fd, StreamRelease &release) {
    if (!release.serial) {
      return 0;
    }
    DeferCancellation guard;
    const int saved = errno;
    int redirect = -1;
    DeferredSignals signals;
    signals.block();
    {
      // An exiting thread can still be registered if libc or the
      // publication wait never returned.
      std::lock_guard lock(closing_mutex_);
      auto it = publications_.find(fd);
      if (it != publications_.end() && it->second.closing == &release) {
        it->second.closing = nullptr;
      }
      if (release.redirect) {
        redirect = *release.redirect;
        release.redirect.reset();
      }
    }
    release.serial = 0;
    int rc = retire_references(
        signals, guard, [&] { return reconcile_dup_target(std::exchange(release.displaced, {})); },
        release.exiting);
    signals.restore();
    // Both operations have finished. If the duplicate survived,
    // the stream detached the GPU file before the swap. A later
    // fopen, even of the same inode, is an independent description.
    // Probe only on error, outside locks and with the caller's mask.
    if (!release.exiting && rc < 0 && redirect >= 0 &&
        real().fcntl(redirect, kDupfdQuery, fd) != 1) {
      rc = 0;
    }
    errno = saved;
    return rc;
  }

  uint64_t before_publication() const { return fd_serial_.load(); }

  uint64_t publication(int fd) {
    std::lock_guard lock(closing_mutex_);
    const auto it = publications_.find(fd);
    return it != publications_.end() ? it->second.serial : 0;
  }

  bool forget_publication(int fd, uint64_t serial) {
    std::lock_guard lock(fd_mutex_);
    std::lock_guard closing_lock(closing_mutex_);
    auto it = publications_.find(fd);
    if (it == publications_.end() || it->second.serial != serial) {
      return false;
    }
    sysfs_fds_.erase(fd);
    publications_.erase(it);
    return true;
  }

  // A blocked flush can detach a newer publication. Even an occupied
  // slot may have been recycled by a native socket or pipe allocation.
  int stream_closed(int fd, uint64_t serial, const StreamRelease &release) {
    DeferCancellation guard;
    DeferredSignals signals;
    signals.block();
    const auto retire = [&] {
      const auto closed = [&] { return !file_identity(fd) && errno == EBADF; };
      {
        // An ordinary duplicate has only a stamp. Its close must stay
        // independent of a driver allocation in progress.
        std::lock_guard lock(closing_mutex_);
        auto it = publications_.find(fd);
        const bool routed = it != publications_.end() && it->second.routed;
        if (!routed && !release.redirect && publishing_fd_.load() != fd) {
          if (it != publications_.end() && (it->second.serial == serial || closed())) {
            publications_.erase(it);
          }
          return 0;
        }
      }
      auto lifecycle = lock_fd_lifecycle();
      if (!release.exiting) {
        (void)wait_for_fds(lifecycle, -1, fd, nullptr, &signals);
      }
      DisplacedFd displaced;
      {
        std::lock_guard lock(fd_mutex_);
        bool newer = false;
        {
          std::lock_guard closing_lock(closing_mutex_);
          const auto it = publications_.find(fd);
          if (it == publications_.end()) {
            return 0;
          }
          // A redirect can itself publish a GPU file before libc
          // detaches it. On exit require vacancy for that newer route
          // and leave any other registered closer its own reference.
          if (release.exiting && it->second.closing != &release &&
              (it->second.closing || !closed())) {
            return 0;
          }
          newer = it->second.serial != serial && !it->second.stream_reused;
          if (newer && !it->second.routed) {
            return 0;
          }
        }
        if (!closed()) {
          if (newer && sysfs_fds_.contains(fd)) {
            return 0;
          }
          int error = 0;
          if (dup_source_locked(fd, fd, error, true).tracked() || (error && error != EBADF)) {
            return 0;
          }
        }
        displaced = publish_route_locked(fd, {}, false);
      }
      lifecycle.unlock();
      return retire_references(
          signals, guard, [&] { return reconcile_dup_target(std::move(displaced)); },
          release.exiting);
    };
    const int rc = retire();
    signals.restore();
    return rc;
  }

  // Exiting on restoration of the caller's signal mask can lose a
  // successful native open. Retire it only if no close or redirect
  // intervened. Never speculate about ownership after observed reuse.
  void abandon_open(int fd, uint64_t before, uint64_t closing) {
    using rocjitsu::PrivateKfdFd;
    if (fd < 0) {
      return;
    }
    std::unique_lock lock(fd_lifecycle_mutex_, std::try_to_lock);
    if (lock && !PrivateKfdFd::Replacement::blocks(fd, -1)) {
      PrivateKfdFd::discard_if(fd, [&] {
        return fd_serial_.load() == before && PrivateKfdFd::before_open() == closing;
      });
    }
  }

  // libc allocates a new open file description even when reopening the
  // same inode. Retire only a close that predates the allocation. Pinning
  // the old file to compare it would change last-close and flush semantics.
  template <typename Open, typename Number> auto *open_native_stream(Open open, Number number) {
    const uint64_t before = fd_serial_.load();
    const auto closing = rocjitsu::PrivateKfdFd::before_open();
    decltype(open()) stream = nullptr;
    auto abandon = [&] {
#ifdef __GLIBC__
      if constexpr (std::is_same_v<decltype(stream), FILE *>) {
        if (stream) {
          const int fd = number(stream);
          dispose_stream(stream);
          abandon_open(fd, before, closing);
        }
      }
#endif
    };
    rocjitsu::with_exit_cleanup(
        abandon, [&] { rocjitsu::PrivateKfdFd::install([&] { return stream = open(); }); });
    if (stream) {
      const int fd = number(stream);
      rocjitsu::PrivateKfdFd::delivered(fd, closing);
      retire_close(fd, before);
      // Disarm cancellation of an earlier open without hiding any stale
      // backend reference from the next interposed open or close.
      std::lock_guard lock(closing_mutex_);
      auto it = publications_.find(fd);
      if (it != publications_.end() && it->second.serial <= before) {
        it->second.serial = ++fd_serial_;
        it->second.stream_reused = true;
      }
    }
    return stream;
  }

  FILE *open_stream(const char *path, const char *mode) {
    return open_native_stream([&] { return real().fopen(path, mode); }, fileno);
  }

  DIR *open_directory(const char *path) {
    return open_native_stream([&] { return real().opendir(path); }, dirfd);
  }

  // Native open can block. Stamp its start so that a later close or dup2
  // on the returned number cannot be mistaken for stale tracking.
  int open_file(int dirfd, const char *path, int flags, mode_t mode,
                const std::string *sysfs = nullptr) {
    const uint64_t before = fd_serial_.load();
    const auto closing = rocjitsu::PrivateKfdFd::before_open();
    if (auto snapshot = publish_proc_maps_snapshot(path, flags, [&](int fd, ProcSnapshot &output) {
          return finish_open(fd, before, closing, sysfs, &output);
        })) {
      return *snapshot;
    }
    int fd = -1;
    auto abandon = [&] { abandon_open(fd, before, closing); };
    rocjitsu::with_exit_cleanup(abandon, [&] {
      rocjitsu::PrivateKfdFd::install([&] { return fd = real().openat(dirfd, path, flags, mode); });
    });
    return finish_open(fd, before, closing, sysfs, nullptr);
  }

  int finish_open(int fd, uint64_t before, uint64_t closing, const std::string *sysfs,
                  ProcSnapshot *output) {
    if (fd < 0) {
      return fd;
    }
    DeferCancellation guard;
    rocjitsu::PrivateKfdFd::delivered(fd, closing);
#ifdef RJ_INTERPOSER_TEST_HOOKS
    if (sysfs) {
      test_fd_operation(fd);
    }
#endif
    auto lifecycle = lock_fd_lifecycle();
    if (output) {
      output->file().release();
    }
    // A fresh allocation proves that a previous file detached. A
    // handler opening its own vacant redirect target can publish this
    // file now. Wait only for other threads to finish publication.
    (void)wait_for_route(lifecycle, fd);
    if (!retire_close(fd, before)) {
      return fd;
    }
    // fclose can bypass interposed close and leave a counted backend
    // reference. Release only the stale route for this particular slot.
    const uint64_t serial = publication(fd);
    if (serial > before) {
      return fd;
    }
    if (!serial && !sysfs) {
      return fd;
    }
    auto displaced = publish_fd(fd, std::nullopt);
    if (sysfs) {
      track_sysfs(fd, *sysfs);
    }
    if (!displaced.kfd && !displaced.drm.file_id) {
      return fd;
    }
    // Interposed reuse changes the stamp, even for a reopen of the same
    // inode. Native allocators such as pipe2 can reuse the slot silently.
    struct Unreturned {
      int fd;
      uint64_t serial;
      std::optional<FileIdentity> identity;
    } unreturned{fd, stamp_publication(fd, sysfs != nullptr), file_identity(fd)};
    lifecycle.unlock();
    pthread_cleanup_push(
        +[](void *arg) {
          const auto &file = *static_cast<Unreturned *>(arg);
          auto lock = ctx.lock_fd_lifecycle();
          (void)ctx.wait_for_route(lock, file.fd);
          if (ctx.forget_publication(file.fd, file.serial) && file.identity &&
              file_identity(file.fd) == file.identity) {
            ctx.close_unlocked(file.fd, lock);
          }
        },
        &unreturned);
    reconcile_dup_target(std::move(displaced), &guard);
    pthread_cleanup_pop(0);
    if (!sysfs) {
      forget_publication(fd, unreturned.serial);
    }
    return fd;
  }

  /// @brief Drop one fd or reservation reference while fd_mutex_ is held.
  /// @returns The identity and lease of the file when its final reference went.
  [[nodiscard]] DrmFinalRelease release_drm_file_locked(const DrmFileToken &state) {
    if (!state) {
      return {};
    }
    if (state->open_fds == 0) {
      util::Logger::warn("DRM file refcount underflow, id=", state->id);
      return {};
    }
    --state->open_fds;
    if (state->open_fds != 0) {
      return {};
    }
    return {state->id, std::move(state->backend_lease), std::move(state->pm4_queues)};
  }

  /// @brief Cancel the file's PM4 queues, reap GEM, then drop the backend lease.
  /// @details Must run with NO interposer lock held.
  int complete_drm_release(DrmFinalRelease release, const DeferCancellation *guard = nullptr) {
    if (auto *driver = dynamic_cast<SimulatedKfd *>(release.lease.local().get())) {
      for (const auto &[context_ring, queue] : release.queues) {
        driver->retire_pm4_queue(queue.key);
      }
    }
    if (release.file_id) {
      reap_gem_for_drm_file(*release.file_id);
    }
    // Free the buckets as well before a cancellable final RPC.
    decltype(release.queues){}.swap(release.queues);
    // Release explicitly so the interposed close can report a final KFD or RPC
    // error. Implicit RAII callers may ignore the result after cleanup.
    return release.lease.release(guard);
  }

  /// @brief Track a newly opened synthetic DRM fd.
  /// @param lease Taken by reference and moved in LAST, after every operation that can
  /// throw. Owning it here across an allocation failure would destroy it during the
  /// unwind -- while the CALLER still holds the fd-lifecycle lock, since callee objects
  /// die first -- and releasing a lease reaches release_local_open() and so init_mutex_,
  /// which is the one order lock_fd_lifecycle() forbids. Leaving it with the caller
  /// means a failure releases it at the caller's scope exit, after that lock is gone.
  void track_drm(int fd, uint32_t render_minor, FileIdentity identity, DrmBackendLease &lease) {
    auto state = std::make_shared<DrmFileState>();
    state->identity = identity;
    state->render_minor = render_minor;
    state->open_fds = 1;
    std::lock_guard lock(fd_mutex_);
    state->id = next_drm_file_id_++;
    stamp_publication(fd);
    auto [it, inserted] = drm_fds_.emplace(fd, state);
    assert(inserted); // publish_fd discarded any stale route.
    it->second->backend_lease = std::move(lease);
  }

  /// @brief True if @p file's leased backend is a local SimulatedKfd.
  /// @details Routing question, so it consults the FILE's immutable lease rather
  /// than the mutable published driver. GEM/VM work belongs to the page table of the
  /// backend that owns the file.
  bool drm_file_is_simulated(const DrmFileToken &file) {
    if (!file) {
      return false;
    }
    const auto &local = file->backend_lease.local();
    return dynamic_cast<SimulatedKfd *>(local.get()) != nullptr;
  }

  bool drm_file_is_remote(const DrmFileToken &file) {
    return file && file->backend_lease.is_remote();
  }

  /// @brief The SimulatedKfd serving @p file, or null.
  SimulatedKfd *drm_file_simulated(const DrmFileToken &file) {
    if (!file) {
      return nullptr;
    }
    return dynamic_cast<SimulatedKfd *>(file->backend_lease.local().get());
  }

  /// @brief Pin the DRM file currently tracked at @p fd.
  /// @details The fd-table lifecycle lock is required when this reservation must
  /// stay paired with a following kernel fd operation such as dup(). An ioctl may
  /// call this directly: fd_mutex_ makes the lookup and increment atomic with
  /// untracking, and the returned shared state remains valid if close races later.
  DrmFileToken reserve_drm_file(int fd) {
    std::lock_guard lock(fd_mutex_);
    auto it = drm_fds_.find(fd);
    if (it == drm_fds_.end() || !it->second->identity ||
        it->second->identity != file_identity(fd)) {
      return nullptr;
    }
    ++it->second->open_fds;
    return it->second;
  }

  /// @brief Release a token obtained from reserve_drm_file().
  /// @details Final GEM cleanup runs outside fd_mutex_ and any lifecycle lock.
  void release_drm_file_reservation(const DrmFileToken &state) {
    if (!state) {
      return;
    }
    DrmFinalRelease release;
    {
      std::lock_guard lock(fd_mutex_);
      release = release_drm_file_locked(state);
    }
    // A reservation CAN be the final reference (a racing close dropped the fd's own
    // reference first), so this must run the same completion as close(): reap, then
    // drop the lease, which re-evaluates a pending shutdown.
    complete_drm_release(std::move(release));
  }

  /// @brief Scoped ioctl reservation that preserves the ioctl's final errno.
  class DrmFileReservation {
  public:
    DrmFileReservation(InterposerContext &context, DrmFileToken file)
        : context_(&context), file_(std::move(file)) {}
    DrmFileReservation(const DrmFileReservation &) = delete;
    DrmFileReservation &operator=(const DrmFileReservation &) = delete;
    DrmFileReservation(DrmFileReservation &&other) noexcept
        : context_(std::exchange(other.context_, nullptr)), file_(std::move(other.file_)) {}
    DrmFileReservation &operator=(DrmFileReservation &&) = delete;
    ~DrmFileReservation() { reset(); }

    void reset() {
      if (!context_) {
        return;
      }
      const int saved_errno = errno;
      InterposerContext *context = std::exchange(context_, nullptr);
      context->release_drm_file_reservation(file_);
      file_.reset();
      errno = saved_errno;
    }

    [[nodiscard]] const DrmFileToken &file() const { return file_; }

  private:
    InterposerContext *context_;
    DrmFileToken file_;
  };

  /// @brief Capture a stable DRM-file identity for one ioctl invocation.
  [[nodiscard]] DrmFileReservation reserve_drm_file_for_ioctl(int fd) {
    return DrmFileReservation(*this, reserve_drm_file(fd));
  }

  /// @brief Reconcile DRM tracking after a successful descriptor duplication.
  /// @details Replaces stale target tracking even when @p state is null, so an
  /// ordinary duplicate cannot inherit a recycled synthetic DRM identity. A
  /// non-null state consumes the source reservation as the new fd's reference.
  /// @returns The identity of a displaced DRM file whose final reference was
  /// removed, if any. The caller performs GEM cleanup after releasing the
  /// lifecycle lock.
  [[nodiscard]] DrmFinalRelease commit_drm_dup_locked(int fd, const DrmFileToken &state) {
    if (fd < 0) {
      return {};
    }
    DrmFinalRelease displaced_release;
    if (auto stale = drm_fds_.find(fd); stale != drm_fds_.end()) {
      auto displaced = std::move(stale->second);
      if (state) {
        stale->second = state;
      } else {
        drm_fds_.erase(stale);
      }
      ++retired_render_routes_;
      displaced_release = release_drm_file_locked(displaced);
    } else if (state) {
      drm_fds_.emplace(fd, state);
    }
    return displaced_release;
  }

  static uint32_t drm_render_minor(const DrmFileToken &file) {
    return file ? file->render_minor : 128;
  }

  uint64_t retired_render_routes() const { return retired_render_routes_.load(); }

  // Use the identity from the actual stat reply. A fixed dup may have
  // installed a retained render file before publishing its target route.
  std::optional<uint32_t> render_minor_for_stat(int fd, FileIdentity file) {
    std::lock_guard lock(fd_mutex_);
    auto lookup = [&](int slot) -> std::optional<uint32_t> {
      auto it = drm_fds_.find(slot);
      if (it != drm_fds_.end() && it->second->identity == file) {
        return it->second->render_minor;
      }
      return {};
    };
    if (auto minor = lookup(fd)) {
      return minor;
    }
    for (auto *watch = pending_sources_; watch; watch = watch->next) {
      // An allocating dup knows its result only after returning.
      // A fixed redirect may already have copied that pending alias.
      if (watch->target >= 0 && watch->target != fd) {
        continue;
      }
      if (!watch->stale_source) {
        if (auto minor = lookup(watch->source)) {
          return minor;
        }
      }
      for (auto [slot, live] : watch->indirect) {
        if (live) {
          if (auto minor = lookup(slot)) {
            return minor;
          }
        }
      }
      if (watch->initial.drm && watch->initial.drm->identity == file) {
        return watch->initial.drm->render_minor;
      }
      for (const auto &previous : watch->files) {
        if (previous->file.drm && previous->file.drm->identity == file) {
          return previous->file.drm->render_minor;
        }
      }
    }
    return {};
  }

  /// @brief Allocate a syncobj handle in @p file's private namespace.
  int create_syncobj(const DrmFileToken &file, uint32_t flags, uint32_t *handle) {
    if (!handle || (flags & ~DRM_SYNCOBJ_CREATE_SIGNALED) != 0) {
      return -EINVAL;
    }
    if (!file) {
      return -EBADF;
    }
    std::lock_guard lock(fd_mutex_);
    auto &state = *file;
    if (state.syncobj_entries.size() == std::numeric_limits<uint32_t>::max()) {
      return -ENOSPC;
    }
    uint32_t candidate = state.next_syncobj_handle++;
    while (candidate == 0 || state.syncobj_entries.count(candidate) != 0) {
      candidate = state.next_syncobj_handle++;
    }
    auto entry = std::make_shared<SyncobjEntry>();
    entry->has_fence = (flags & DRM_SYNCOBJ_CREATE_SIGNALED) != 0;
    entry->signaled = entry->has_fence;
    if (entry->has_fence) {
      entry->binary_fence = std::make_shared<SyncobjFence>();
      entry->binary_fence->signaled.store(true, std::memory_order_relaxed);
    }
    state.syncobj_entries.emplace(candidate, std::move(entry));
    *handle = candidate;
    return 0;
  }

  /// @brief Remove a syncobj handle from @p file's private namespace.
  int destroy_syncobj(const DrmFileToken &file, uint32_t handle) {
    if (!file) {
      return -EBADF;
    }
    std::lock_guard lock(fd_mutex_);
    if (file->syncobj_entries.erase(handle) == 0) {
      return -EINVAL;
    }
    return 0;
  }

  /// @brief Allocate nonzero context IDs or query/remove one in this DRM file.
  int drm_context(const DrmFileToken &file, drm_amdgpu_ctx *argument) {
    if (!file) {
      return -EBADF;
    }
    const auto request = argument->in;
    // Serialize with CS acceptance; callbacks run only after dropping fd_mutex_.
    std::lock_guard submission_lock(file->submission_mutex);
    if (request.op == AMDGPU_CTX_OP_FREE_CTX) {
      std::vector<uint64_t> retired;
      {
        std::lock_guard lock(fd_mutex_);
        if (!file->contexts.erase(request.ctx_id)) {
          return -EINVAL;
        }
        std::erase_if(file->pm4_queues, [&](const auto &entry) {
          if ((entry.first >> 32) != request.ctx_id) {
            return false;
          }
          retired.push_back(entry.second.key);
          return true;
        });
      }
      if (auto *driver = dynamic_cast<SimulatedKfd *>(file->backend_lease.local().get())) {
        for (uint64_t key : retired) {
          driver->retire_pm4_queue(key);
        }
      }
      return 0;
    }
    std::lock_guard lock(fd_mutex_);
    switch (request.op) {
    case AMDGPU_CTX_OP_ALLOC_CTX: {
      uint32_t id = file->next_context_id++;
      while (!id || file->contexts.count(id)) {
        id = file->next_context_id++;
      }
      file->contexts.insert(id);
      argument->out.alloc.ctx_id = id;
      return 0;
    }
    case AMDGPU_CTX_OP_QUERY_STATE:
    case AMDGPU_CTX_OP_QUERY_STATE2:
      if (!file->contexts.count(request.ctx_id)) {
        return -EINVAL;
      }
      std::memset(&argument->out, 0, sizeof(argument->out));
      return 0;
    default:
      return -EINVAL;
    }
  }

  /// @brief Track the DRM file's compute VMID reservation.
  int drm_vm(const DrmFileToken &file, uint32_t operation) {
    if (!file) {
      return -EBADF;
    }
    std::lock_guard lock(fd_mutex_);
    if (operation == AMDGPU_VM_OP_RESERVE_VMID) {
      file->vmid_reserved = true;
      return 0;
    }
    if (operation == AMDGPU_VM_OP_UNRESERVE_VMID) {
      file->vmid_reserved = false;
      return 0;
    }
    return -EINVAL;
  }

  int update_syncobjs(const DrmFileToken &file, uint64_t handles_address, uint64_t points_address,
                      uint32_t count, bool reset) {
    std::vector<uint32_t> handles;
    std::vector<uint64_t> points(count, 0);
    if (int result = snapshot_user_array(handles_address, count, handles); result != 0) {
      return result;
    }
    if (points_address) {
      if (int result = snapshot_user_array(points_address, count, points); result != 0) {
        return result;
      }
    }
    if (!file) {
      return -EBADF;
    }
    {
      std::lock_guard lock(fd_mutex_);
      for (uint32_t handle : handles) {
        if (!lookup_syncobj_locked(file, handle)) {
          return -ENOENT;
        }
      }
      for (size_t i = 0; i < handles.size(); ++i) {
        auto entry = lookup_syncobj_locked(file, handles[i]);
        if (reset) {
          *entry = {};
        } else {
          signal_syncobj_locked(entry, points[i]);
        }
      }
    }
    notify_syncobj_waiters(file);
    return 0;
  }

  int query_syncobjs(const DrmFileToken &file, const drm_syncobj_timeline_array &request) {
    if (request.flags & ~DRM_SYNCOBJ_QUERY_FLAGS_LAST_SUBMITTED) {
      return -EINVAL;
    }
    std::vector<uint32_t> handles;
    if (int result = snapshot_user_array(request.handles, request.count_handles, handles);
        result != 0) {
      return result;
    }
    if (!file) {
      return -EBADF;
    }
    std::vector<uint64_t> points;
    {
      std::lock_guard lock(fd_mutex_);
      for (uint32_t handle : handles) {
        auto entry = lookup_syncobj_locked(file, handle);
        if (!entry) {
          return -ENOENT;
        }
        refresh_syncobj_locked(*entry);
        points.push_back(request.flags & DRM_SYNCOBJ_QUERY_FLAGS_LAST_SUBMITTED
                             ? entry->submitted_point
                             : entry->signaled_point);
      }
    }
    const size_t bytes = points.size() * sizeof(uint64_t);
    iovec local{points.data(), bytes};
    iovec remote{reinterpret_cast<void *>(request.points), bytes};
    return process_vm_writev(getpid(), &local, 1, &remote, 1, 0) == static_cast<ssize_t>(bytes)
               ? 0
               : -EFAULT;
  }

  static std::shared_ptr<SyncobjFence> syncobj_fence_locked(const SyncobjEntry &entry,
                                                            uint64_t point) {
    if (!point) {
      return entry.binary_fence;
    }
    auto it = entry.timeline_fences.lower_bound(point);
    return it == entry.timeline_fences.end() ? nullptr : it->second;
  }

  static void refresh_syncobj_locked(SyncobjEntry &entry) {
    entry.signaled = entry.binary_fence && entry.binary_fence->is_signaled();
    for (auto it = entry.timeline_fences.rbegin(); it != entry.timeline_fences.rend(); ++it) {
      if (!it->second->is_signaled()) {
        continue;
      }
      entry.signaled_point = std::max(entry.signaled_point, it->first);
      // Keep the completed boundary so waits on earlier points still resolve.
      // Exported fence snapshots retain their own references to old payloads.
      entry.timeline_fences.erase(entry.timeline_fences.begin(), std::prev(it.base()));
      break;
    }
  }

  /// @brief Append a timeline point while retaining all preceding work.
  /// @details Fence payloads are immutable once published, including exported snapshots.
  static void append_timeline_fence_locked(SyncobjEntry &entry, uint64_t point,
                                           std::shared_ptr<SyncobjFence> fence) {
    if (entry.binary_fence && entry.binary_fence != fence && !entry.binary_fence->is_signaled()) {
      auto chain = std::make_shared<SyncobjFence>();
      chain->dependencies = {std::move(fence), entry.binary_fence};
      fence = std::move(chain);
    }
    entry.timeline_fences[point] = fence;
    entry.binary_fence = std::move(fence);
    entry.submitted_point = std::max(entry.submitted_point, point);
    entry.has_fence = true;
  }

  int transfer_syncobj(const DrmFileToken &file, const drm_syncobj_transfer request) {
    if (!file) {
      return -EBADF;
    }
    if ((request.flags & ~DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT) || request.pad) {
      return -EINVAL;
    }
    {
      std::unique_lock lock(fd_mutex_);
      auto source = lookup_syncobj_locked(file, request.src_handle);
      auto target = lookup_syncobj_locked(file, request.dst_handle);
      if (!source || !target) {
        return -ENOENT;
      }
      // Linux bounds WAIT_FOR_SUBMIT transfer waits to five seconds. Wait for
      // the payload to exist, not for its GPU work to finish; retain the source
      // and destination objects across handle deletion and replacement.
      timespec deadline{};
      if (clock_gettime(CLOCK_MONOTONIC, &deadline) != 0) {
        return -errno;
      }
      deadline.tv_sec += 5;
      std::shared_ptr<SyncobjFence> fence;
      while (true) {
        const uint32_t generation = file->syncobj_generation.load(std::memory_order_acquire);
        fence = syncobj_fence_locked(*source, request.src_point);
        if (fence) {
          break;
        }
        if (!(request.flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT)) {
          return -EINVAL;
        }
        lock.unlock();
        const long rc = futex_wait_until(file->syncobj_generation, generation, &deadline);
        const int wait_errno = errno;
        lock.lock();
        if (rc == 0 || wait_errno == EAGAIN) {
          continue;
        }
        return wait_errno == ETIMEDOUT ? -ETIME : -wait_errno;
      }
      if (request.dst_point) {
        append_timeline_fence_locked(*target, request.dst_point, std::move(fence));
      } else {
        target->timeline_fences.clear();
        target->submitted_point = target->signaled_point = 0;
        target->binary_fence = std::move(fence);
      }
      target->has_fence = true;
      refresh_syncobj_locked(*target);
    }
    notify_syncobj_waiters(file);
    return 0;
  }

  // The fd table and fence state are process-local, like the simulated DRM file.
  // Keep a private eventfd duplicate for poll notification after the export fd closes.
  int create_sync_file_locked(const std::shared_ptr<SyncobjFence> &fence, DisplacedFd &displaced) {
    auto object = std::make_shared<SyncFile>();
    object->fence = fence;
    const int fd = rocjitsu::PrivateKfdFd::allocate_public(
        [] { return static_cast<int>(syscall(SYS_eventfd2, 0, EFD_CLOEXEC | EFD_NONBLOCK)); });
    if (fd < 0) {
      return -errno;
    }
    object->event_fd = PrivateDrmFd::duplicate(fd);
    // Prepare the legacy probe before the first export as well, so a
    // later fixed dup can validate the fence at the descriptor limit.
    const int same = object->event_fd ? same_eventfd(*object->event_fd, fd) : -1;
    if (same <= 0) {
      const int error = same < 0 ? errno : EBADF;
      real().close(fd);
      return -error;
    }
    displaced = publish_route_locked(fd, {{}, {}, object, {}});
    object->refresh();
    return fd;
  }

  struct ExportRelease {
    DeferCancellation guard;
    DisplacedFd displaced;
    ~ExportRelease() { ctx.reconcile_dup_target(std::move(displaced)); }
  };

  int export_syncobj(const DrmFileToken &file, drm_syncobj_handle &request) {
    ExportRelease release;
    if (request.pad || request.flags != DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE) {
      return -EINVAL;
    }
    auto lifecycle = lock_fd_lifecycle();
    std::lock_guard lock(fd_mutex_);
    auto entry = lookup_syncobj_locked(file, request.handle);
    if (!entry) {
      return -ENOENT;
    }
    if (!entry->binary_fence) {
      return -EINVAL;
    }
    const int fd = create_sync_file_locked(entry->binary_fence, release.displaced);
    if (fd < 0) {
      return fd;
    }
    request.fd = fd;
    return 0;
  }

  int import_syncobj(const DrmFileToken &file, drm_syncobj_handle &request) {
    if (request.pad || request.flags != DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE) {
      return -EINVAL;
    }
    {
      std::lock_guard lock(fd_mutex_);
      auto it = sync_file_fds_.find(request.fd);
      if (it == sync_file_fds_.end() || same_eventfd(*it->second->event_fd, request.fd) <= 0) {
        return -EINVAL;
      }
      const auto &object = it->second;
      auto entry = lookup_syncobj_locked(file, request.handle);
      if (!entry) {
        return -ENOENT;
      }
      entry->timeline_fences.clear();
      entry->submitted_point = entry->signaled_point = 0;
      entry->binary_fence = object->fence;
      entry->has_fence = true;
      refresh_syncobj_locked(*entry);
      file->imported_sync_fence = true;
    }
    notify_syncobj_waiters(file);
    return 0;
  }

  std::optional<int> merge_sync_files(int fd, sync_merge_data *arg) {
    ExportRelease release;
    auto lifecycle = lock_fd_lifecycle();
    if (!wait_for_route(lifecycle, fd)) {
      return -EBUSY;
    }
    {
      std::lock_guard lock(fd_mutex_);
      auto first = sync_file_fds_.find(fd);
      if (first == sync_file_fds_.end() || same_eventfd(*first->second->event_fd, fd) <= 0) {
        return std::nullopt;
      }
    }
    // A native ioctl may reject the request without ever touching arg.
    auto &request = *arg;
    // Either wait can drop the lifecycle lock. Resolve the pair only
    // when neither slot is awaiting publication under the same lock.
    while (rocjitsu::PrivateKfdFd::Replacement::blocks(-1, request.fd2)) {
      if (!wait_for_route(lifecycle, request.fd2) || !wait_for_route(lifecycle, fd)) {
        return -EBUSY;
      }
    }
    std::lock_guard lock(fd_mutex_);
    auto first = sync_file_fds_.find(fd);
    if (first == sync_file_fds_.end() || same_eventfd(*first->second->event_fd, fd) <= 0) {
      return std::nullopt;
    }
    if (request.flags || request.pad) {
      return -EINVAL;
    }
    auto second = sync_file_fds_.find(request.fd2);
    if (second == sync_file_fds_.end() ||
        same_eventfd(*second->second->event_fd, request.fd2) <= 0) {
      return -EINVAL;
    }
    auto merged = std::make_shared<SyncobjFence>();
    for (const auto &fence : {first->second->fence, second->second->fence}) {
      if (fence->dependencies.empty()) {
        merged->dependencies.push_back(fence);
      } else {
        merged->dependencies.insert(merged->dependencies.end(), fence->dependencies.begin(),
                                    fence->dependencies.end());
      }
    }
    std::ranges::sort(merged->dependencies);
    merged->dependencies.erase(std::ranges::unique(merged->dependencies).begin(),
                               merged->dependencies.end());
    const int result = create_sync_file_locked(merged, release.displaced);
    if (result < 0) {
      return result;
    }
    request.fence = result;
    return 0;
  }

  /// @brief Copy a caller-owned array without faulting inside the interposer.
  template <typename T>
  static int snapshot_user_array(uint64_t address, uint32_t count, std::vector<T> &snapshot) {
    snapshot.resize(count);
    const size_t bytes = static_cast<size_t>(count) * sizeof(T);
    iovec local{snapshot.data(), bytes};
    iovec remote{reinterpret_cast<void *>(static_cast<uintptr_t>(address)), bytes};
    long copied;
    do {
      copied = process_vm_readv(getpid(), &local, 1, &remote, 1, 0);
    } while (copied < 0 && errno == EINTR);
    return copied == static_cast<long>(bytes) ? 0 : -EFAULT;
  }

  /// @brief Wait for one or all requested points in a DRM-file namespace.
  /// @details Waiters use a per-file generation futex. Producers update the
  /// points under fd_mutex_, increment the generation with release ordering, and
  /// wake all sleepers; waiters recheck state under the same mutex after waking.
  int wait_syncobj_timeline(DrmFileReservation &reservation, drm_syncobj_timeline_wait *wait,
                            bool binary = false) {
    const DrmFileToken &file = reservation.file();
    if (!wait) {
      return -EINVAL;
    }
    const drm_syncobj_timeline_wait request = *wait;
    constexpr uint32_t kSupportedFlags =
        DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT |
        DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE | DRM_SYNCOBJ_WAIT_FLAGS_WAIT_DEADLINE;
    if ((request.flags & ~kSupportedFlags) != 0) {
      return -EINVAL;
    }
    if (request.count_handles == 0) {
      return 0;
    }
    std::vector<uint32_t> handles;
    std::vector<uint64_t> points;
    if (int rc = snapshot_user_array(request.handles, request.count_handles, handles); rc != 0) {
      return rc;
    }
    if (!binary) {
      if (int rc = snapshot_user_array(request.points, request.count_handles, points); rc != 0) {
        return rc;
      }
    }
    if (!file) {
      return -EBADF;
    }
    std::vector<std::shared_ptr<SyncobjEntry>> entries;
    std::vector<std::shared_ptr<SyncobjFence>> fences;
    if (binary) {
      points.resize(request.count_handles, 0);
    }
    fences.resize(request.count_handles);
    entries.reserve(request.count_handles);
    std::unique_lock lock(fd_mutex_, std::defer_lock);
    // Native exit bypasses C++ destructors with -fno-exceptions. Keep cleanup
    // registered through the wait and its normal resource release.
    struct WaitCleanup {
      std::unique_lock<std::mutex> *lock;
      std::vector<uint32_t> *handles;
      std::vector<uint64_t> *points;
      std::vector<std::shared_ptr<SyncobjEntry>> *entries;
      std::vector<std::shared_ptr<SyncobjFence>> *fences;
      DrmFileReservation *reservation;
    } cleanup{&lock, &handles, &points, &entries, &fences, &reservation};
    const auto release_wait = +[](void *argument) {
      auto &state = *static_cast<WaitCleanup *>(argument);
      const int saved_errno = errno;
      if (state.lock->owns_lock()) {
        state.lock->unlock();
      }
      std::vector<uint32_t>{}.swap(*state.handles);
      std::vector<uint64_t>{}.swap(*state.points);
      std::vector<std::shared_ptr<SyncobjEntry>>{}.swap(*state.entries);
      std::vector<std::shared_ptr<SyncobjFence>>{}.swap(*state.fences);
      state.reservation->reset();
      errno = saved_errno;
    };
    int result;
    pthread_cleanup_push(release_wait, &cleanup);
    result = [&]() -> int {
      lock.lock();
      for (uint32_t i = 0; i < request.count_handles; ++i) {
        auto it = file->syncobj_entries.find(handles[i]);
        if (it == file->syncobj_entries.end()) {
          return -ENOENT;
        }
        entries.push_back(it->second);
      }
      const bool wait_all = (request.flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL) != 0;
      const bool wait_for_submit = (request.flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT) != 0;
      const bool wait_available = (request.flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE) != 0;
      // The kernel validates fence availability once when the wait begins. A later
      // unrelated wakeup must not turn a valid pending wait into EINVAL.
      if (!wait_for_submit && !wait_available) {
        for (uint32_t i = 0; i < request.count_handles; ++i) {
          fences[i] = syncobj_fence_locked(*entries[i], points[i]);
          const bool submitted = fences[i] != nullptr;
          if (!submitted) {
            return -EINVAL;
          }
        }
      }
      const auto evaluate = [&]() -> std::pair<int, uint32_t> {
        bool all_ready = true;
        bool any_ready = false;
        uint32_t first_ready = 0;
        for (uint32_t i = 0; i < request.count_handles; ++i) {
          if (!fences[i]) {
            fences[i] = syncobj_fence_locked(*entries[i], points[i]);
          }
          const bool submitted = fences[i] != nullptr;
          if (submitted && !wait_available && fences[i]->is_failed()) {
            return {-EIO, 0};
          }
          const bool ready = submitted && (wait_available || fences[i]->is_signaled());
          all_ready = all_ready && ready;
          if (!wait_all && ready && !any_ready) {
            first_ready = i;
            any_ready = true;
          }
        }
        return {(wait_all ? all_ready : any_ready) ? 1 : 0, first_ready};
      };

      while (true) {
        auto &generation_word =
            file->imported_sync_fence ? imported_syncobj_generation_ : file->syncobj_generation;
        const uint32_t generation = generation_word.load(std::memory_order_acquire);
        auto [state, first_ready] = evaluate();
        if (state < 0) {
          return state;
        }
        if (state > 0) {
          wait->first_signaled = wait_all ? std::numeric_limits<uint32_t>::max() : first_ready;
          return 0;
        }

        timespec now{};
        if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
          return -errno;
        }
        const int64_t now_ns = static_cast<int64_t>(now.tv_sec) * 1'000'000'000LL + now.tv_nsec;
        if (request.timeout_nsec <= now_ns) {
          return -ETIME;
        }
        lock.unlock();
        const timespec deadline{static_cast<time_t>(request.timeout_nsec / 1'000'000'000LL),
                                static_cast<long>(request.timeout_nsec % 1'000'000'000LL)};
        // This user-space model cannot recover which signal interrupted futex(2),
        // so it cannot apply the kernel ioctl layer's SA_RESTART decision. Surface
        // EINTR consistently and let callers retry; the focused regression pins
        // that documented difference from the in-kernel DRM implementation.
        const long rc = futex_wait_until(generation_word, generation, &deadline);
        const int wait_errno = errno;
        lock.lock();
        if (rc == 0 || wait_errno == EAGAIN) {
          continue;
        }
        if (wait_errno == ETIMEDOUT) {
          return -ETIME;
        }
        if (wait_errno == EINTR) {
          return -EINTR;
        }
        return -wait_errno;
      }
    }();
    release_wait(&cleanup);
    pthread_cleanup_pop(0);
    return result;
  }

  /// @brief Publish a completed binary or timeline fence under fd_mutex_.
  static void signal_syncobj_locked(const std::shared_ptr<SyncobjEntry> &entry, uint64_t point) {
    if (!entry) {
      return;
    }
    entry->has_fence = true;
    entry->signaled = true;
    if (point == 0) {
      entry->submitted_point = 0;
      entry->signaled_point = 0;
      entry->timeline_fences.clear();
      entry->binary_fence = std::make_shared<SyncobjFence>();
      entry->binary_fence->signaled.store(true, std::memory_order_release);
      return;
    }
    // A host signal appends a completed payload; preceding GPU work still
    // belongs to the timeline and must not be completed through another handle.
    auto fence = std::make_shared<SyncobjFence>();
    fence->signaled.store(true, std::memory_order_release);
    append_timeline_fence_locked(*entry, point, std::move(fence));
  }

  /// @brief Resolve one handle while fd_mutex_ is held.
  static std::shared_ptr<SyncobjEntry> lookup_syncobj_locked(const DrmFileToken &file,
                                                             uint32_t handle) {
    if (!file || handle == 0) {
      return nullptr;
    }
    auto entry = file->syncobj_entries.find(handle);
    return entry != file->syncobj_entries.end() ? entry->second : nullptr;
  }

  /// @brief Advance the per-file generation and wake every futex waiter.
  void notify_syncobj_waiters(const DrmFileToken &file) {
    if (!file) {
      return;
    }
    file->syncobj_generation.fetch_add(1, std::memory_order_release);
    futex_wake_all(file->syncobj_generation);
    imported_syncobj_generation_.fetch_add(1, std::memory_order_release);
    futex_wake_all(imported_syncobj_generation_);
    std::lock_guard lock(fd_mutex_);
    for (const auto &[fd, object] : sync_file_fds_) {
      object->refresh();
    }
  }

  bool create_local_vm(const std::string &config_path, const std::string &config_json) {
    rj_vm_t *created_vm = nullptr;
    if (rj_vm_create_from_string(config_json.c_str(), RJ_VM_MODE_LOCAL, &created_vm) !=
        ROCJITSU_STATUS_SUCCESS) {
      util::Logger::debug_print("rocjitsu: failed to create VM from ", config_path);
      return false;
    }
    // The deleter IS the teardown sequence: stop the engine, join its thread, free
    // the VM. Nothing else may destroy a VM, so the order cannot be got wrong at a
    // call site and cannot be skipped on an unwind path. It runs when the last
    // reference goes away — which is why it must never run ON the engine thread
    // (it would join itself); the engine never takes a driver snapshot, and
    // assert_not_engine_thread() enforces that.
    auto close_status = std::make_shared<std::atomic<int>>(kLocalVmClosePending);
    local_vm_close_status_ = close_status;
    local_vm_ =
        std::shared_ptr<rj_vm_t>(created_vm, [this, owner = getpid(), close_status](rj_vm_t *vm) {
          if (!vm) {
            return;
          }
          if (getpid() != owner) {
            // A forked child inherited this reference. The engine thread does not exist
            // here, so joining it would hang, and the VM belongs to the parent, so
            // destroying it would free state the parent still owns. Abandon it.
            //
            // A child never reaches this deleter under the fork-then-exec contract
            // (owner_pid_ gates every entry point), but the guard is kept because the
            // cost is one comparison and the failure mode -- a child joining a thread
            // that does not exist -- is an unrecoverable hang.
            close_status->store(-ECHILD, std::memory_order_release);
            close_status->notify_all();
            return;
          }
          assert_not_engine_thread();
          if (local_vm_thread_) {
            rocjitsu::request_vm_shutdown(vm, "interposer VM destruction");
            pthread_join(*local_vm_thread_, nullptr);
            local_vm_thread_.reset();
          }
          int result = 0;
          if (rj_vm_destroy_checked(vm) != ROCJITSU_STATUS_SUCCESS) {
            const int close_error = errno != 0 ? errno : EIO;
            result = -close_error;
            util::Logger::warn("rocjitsu: retained local VM after failed process close: ",
                               std::strerror(close_error));
            retain_failed_local_vm(vm);
          }
          close_status->store(result, std::memory_order_release);
          close_status->notify_all();
        });
    // soc is validated alongside vm because rj_vm_run() rejects a null soc BEFORE
    // entering engine->run(); catching it here fails the open with ENODEV instead
    // of relying on the engine thread's readiness backstop.
    if (!local_vm_->vm || !local_vm_->soc || !local_vm_->vm->driver() ||
        local_vm_->vm->driver()->ensure_app_backing() < 0) {
      util::Logger::debug_print("rocjitsu: local VM did not acquire a KFD open");
      local_vm_.reset();
      return false;
    }

    if (rj_vm_load_plugins(local_vm_.get(), config_json.c_str(), nullptr) !=
        ROCJITSU_STATUS_SUCCESS) {
      util::Logger::debug_print("rocjitsu: failed to configure execution plugins");
      local_vm_.reset();
      return false;
    }
    return true;
  }

  /// @brief Abort if called on the local VM engine thread.
  /// @details The VM deleter joins that thread, so running it there would deadlock
  /// on self-join. This holds because the engine never takes a driver snapshot; the
  /// assert is what keeps it true as the engine grows.
  void assert_not_engine_thread() const {
    assert((!local_vm_thread_ || !pthread_equal(*local_vm_thread_, pthread_self())) &&
           "local VM teardown must not run on the engine thread (its deleter joins it)");
  }

  /// @brief Publish a fully-ready local driver. Caller holds init_mutex_.
  /// @details The sole site that stores a non-null active_driver_. Only call after
  /// the engine has started successfully (see get_or_create) so no reader can
  /// observe a half-started device.
  void publish_local_driver_locked(std::shared_ptr<LinuxKfd> driver) {
    // Capture the driver's own internal references (the local VM's bootstrap open
    // for SimulatedKfd; none for GuestKfd) as the "idle" watermark. Nothing
    // app-facing can exist yet: the driver is not published, so no interposed path
    // can have reached it. See local_driver_is_idle_locked().
    local_open_ref_baseline_ = driver ? driver->local_open_ref_count() : 0;
    publish_driver(std::move(driver));
  }

  /// @brief The published SimulatedKfd as an ALIASING snapshot on local_vm_.
  /// @details Shares the VM's control block while pointing at the driver the VM
  /// owns by unique_ptr, so the driver is kept alive by, and cannot outlive, its
  /// VM — without VirtualMachine having to change its ownership at all.
  std::shared_ptr<LinuxKfd> simulated_driver_alias() const {
    return std::shared_ptr<LinuxKfd>(local_vm_, local_vm_->vm->driver());
  }

  /// @brief The owners a local-VM teardown drops, moved out so they can be destroyed
  /// OUTSIDE init_mutex_.
  /// @details Their destruction runs the deleters: the guest's first, because it
  /// captures local_vm_, then the VM's engine stop/join/destroy. None of that may
  /// happen under init_mutex_, which the fd paths wait on. Ordering does not come
  /// from the declaration order of these members -- it comes from the guest deleter
  /// holding its own reference to the VM.
  struct DoomedLocalVm {
    std::shared_ptr<GuestKfd> guest;
    std::shared_ptr<rj_vm_t> vm;
    std::shared_ptr<std::atomic<int>> close_status;
  };

  /// @brief Release the interposer's own references to the local backend.
  /// @details Caller holds init_mutex_. This does NOT free anything directly: it
  /// unpublishes and drops our references, and whoever holds the last one runs the
  /// deleters (guest first, because its deleter captures local_vm_, then the VM's
  /// engine stop/join/destroy). A reader still inside a call keeps its snapshot
  /// alive and frees on its way out, so there is no window in which an in-flight
  /// dereference can touch freed state.
  void destroy_local_vm() {
    publish_driver(nullptr);
    guest_driver_.reset();
    local_vm_.reset();
    local_vm_close_status_.reset();
  }

  /// @brief Launch the local VM engine on an owned (joinable) thread and wait for
  /// component startup to complete before returning.
  /// @returns false if the engine thread could not be created OR a component's
  /// startup() failed (caller unwinds).
  /// @details The thread is owned (not detached) so process teardown can join it
  /// before destroying VM/driver state it reaches. wait_until_started() closes the
  /// window where a short-lived caller could publish and then tear down a device
  /// whose components are still in startup() — the race that faulted the engine in
  /// CommandProcessor::startup() against C++ finalizers. If startup() failed, the
  /// engine already returned an error and stopped, so join the thread and report
  /// failure rather than leaving a published-but-dead device.
  [[nodiscard]] bool start_local_vm() {
    assert(local_vm_ != nullptr);
    assert(!local_vm_thread_);
    // Latch readiness from the THREAD, not just from inside engine->run(): the
    // wait below happens under init_mutex_, so any rj_vm_run() path that returns
    // without reaching run() (e.g. its own argument validation) would otherwise
    // strand this wait forever AND hold init_mutex_ forever — deadlocking every
    // later interposed open/close and the DSO finalizer itself. The engine's own
    // in-band latch wins; this only fires if nothing latched.
    pthread_t thread;
    const int started = pthread_create(
        &thread, nullptr,
        +[](void *argument) -> void * {
          auto *vm = static_cast<rj_vm_t *>(argument);
          const rj_status_t status = rj_vm_run(vm, nullptr);
          vm->engine->latch_startup_if_unlatched(/*failed=*/true);
          if (status != ROCJITSU_STATUS_SUCCESS && vm->engine->wait_until_started()) {
            util::Logger::warn("rocjitsu: local VM failed: ", vm->engine->last_exit().message);
            // rj_vm_run() has joined the engine workers and shut down components
            // and plugins. The host may be blocked on a completion that can no
            // longer arrive. exit() would run the interposer finalizer on this
            // thread and try to join itself, so use the process-level fatal exit.
            std::_Exit(EXIT_FAILURE);
          }
          return nullptr;
        },
        local_vm_.get());
    if (started != 0) {
      util::Logger::warn("rocjitsu: cannot start local VM engine: ", std::strerror(started));
      return false;
    }
    local_vm_thread_ = thread;
    if (!local_vm_->engine->wait_until_started()) {
      // A component's startup() failed; the engine thread already returned. Join it
      // so the caller can safely destroy the VM on the unwind path.
      pthread_join(*local_vm_thread_, nullptr);
      local_vm_thread_.reset();
      util::Logger::debug_print("rocjitsu: local VM engine failed during component startup");
      return false;
    }
    return true;
  }

  /// @brief A GEM buffer object synthesized from a prime (dmabuf) fd.
  /// @details The native DRM emulation has no real GEM objects. EXPORT_DMABUF
  /// hands userspace a dmabuf fd whose KFD allocation flags determine the GPU PTE
  /// MTYPE; PRIME_FD_TO_HANDLE then mints a STABLE, monotonically-increasing GEM
  /// handle (never derived from the fd number). The entry is keyed by that handle,
  /// which shares the mapping's lifetime with submitted jobs: it carries the flags from export
  /// through to GEM_VA (where it lazily mmaps the backing pages used to install the GPU page table)
  /// and lives until DRM_IOCTL_GEM_CLOSE (or until its owning DRM file closes). It deliberately
  /// does NOT die when the transient dmabuf export fd is closed — ROCr closes that fd immediately
  /// after GEM_VA returns, while the GPU mapping must stay live for the caller. Because handles are
  /// not fd-derived, a recycled dmabuf fd number can never resolve to a still-live handle and tear
  /// down an unrelated BO. `dmabuf_fd` is a PRIVATE dup taken at PRIME time and held
  /// only for the lazy backing mmap, so the backing stays valid even if the caller
  /// closes the export fd before GEM_VA (the fd number cannot be recycled out from
  /// under us); `drm_fd` scopes the handle to its DRM file so a file close reaps any
  /// handles the caller never GEM_CLOSE'd.
  /// installed_vas holds the GPU VA ranges mapped from this BO so teardown can
  /// remove the page-table entries before munmapping cpu_ptr.
  ///
  /// `owner` records the SimulatedKfd whose page table actually holds these PTEs,
  /// captured at map time. The local driver may be absent when GEM_CLOSE arrives
  /// (e.g. a remote/DBT-guest backend is active, or — in a forked child — before the
  /// driver is recreated), so teardown unmaps through `owner` only while it is still
  /// the active driver, and skips the unmap otherwise (that page table is gone).
  /// The local driver is created at most once per process and is never recreated
  /// after a shutdown request (see get_or_create), so `owner` can never come to
  /// point at a DIFFERENT driver that reused the address.
  struct GemEntry {
    std::shared_ptr<PrivateDrmFd>
        dmabuf_fd;            ///< Backing retained through lazy mmap and submissions.
    uint64_t drm_file_id = 0; ///< Owning DRM file; the entry is reaped on its last close.
    uint64_t size = 0;
    size_t submission_refs = 0; ///< Jobs retaining backing after the handle closes.
    bool handle_closed = false; ///< Close invalidates the handle; jobs retain its backing.
    uint64_t mmap_offset = 0;
    uint32_t alloc_flags = 0;
    uint32_t export_gpu_id = 0;        ///< Set for VRAM created on this DRM file.
    std::shared_ptr<GemObject> object; ///< Shared with every handle to this backing.
    void *cpu_ptr = nullptr;
    bool sealed_ram = false;
    SimulatedKfd *owner = nullptr;
    std::shared_ptr<RemoteDriver> remote_owner;
    std::vector<GemMapping> installed_vas;
    Unmaps retirement;
  };

  /// @brief Submission-owned BO references, also released on rejected enqueue.
  struct GemSubmissionLease {
    InterposerContext *context;
    std::vector<uint32_t> handles;
    void *fence_view = nullptr;
    size_t fence_view_size = 0;
    bool active = false;
    ~GemSubmissionLease() { release(); }
    void release(SimulatedKfd *executing_driver = nullptr) {
      if (!active && !fence_view) {
        return;
      }
      std::lock_guard lock(context->fd_mutex_);
      if (fence_view) {
        auto mapping_lock = rocjitsu::host_mapping_lock().lock_exclusive();
        InterposerContext::real().munmap(fence_view, fence_view_size);
        fence_view = nullptr;
      }
      if (!active) {
        return;
      }
      for (auto handle : handles) {
        auto it = context->gem_entries_.find(handle);
        assert(it != context->gem_entries_.end() && it->second.submission_refs);
        auto &gem = it->second;
        if (--gem.submission_refs == 0 && gem.handle_closed) {
          context->teardown_gem_entry_locked(gem, executing_driver);
          context->gem_entries_.erase(it);
        }
      }
      active = false;
    }
  };

  static constexpr uint64_t kGemMmapOffsetBase = uint64_t{1} << 48;

  /// @brief Allocate shared BO backing and an offset in the GEM mmap namespace.
  int create_gem(const DrmFileToken &file, const drm_amdgpu_gem_create_in &request,
                 uint32_t *handle) {
    auto *driver = drm_file_simulated(file);
    const auto *gpu = driver ? driver->gpu_info_for_render_minor(file->render_minor) : nullptr;
    if (!gpu) {
      return -ENODEV;
    }
    constexpr uint64_t domains =
        AMDGPU_GEM_DOMAIN_CPU | AMDGPU_GEM_DOMAIN_GTT | AMDGPU_GEM_DOMAIN_VRAM;
    if (!request.bo_size || request.bo_size > (uint64_t{1} << 47) || !(request.domains & domains) ||
        (request.domains & ~domains)) {
      return -EINVAL;
    }
    uint64_t size = (request.bo_size + 4095) & ~uint64_t{4095};
    rocjitsu::PrivateKfdFd temporary(rocjitsu::PrivateKfdFd::Mode::Busy);
    const int fd = temporary.ensure([&] { return rocjitsu::create_memory_backing(size); });
    if (fd < 0) {
      return -errno;
    }
    auto object = std::make_shared<GemObject>();
    if (struct stat st{}; rocjitsu::stat_memory_backing(fd, &st) == 0) {
      object->device = st.st_dev;
      object->inode = st.st_ino;
    }
    object->create_info = request;
    object->create_info.bo_size = size;
    auto backing = PrivateDrmFd::duplicate(fd);
    const int error = errno;
    temporary = {};
    if (!backing) {
      return -error;
    }
    std::lock_guard lock(fd_mutex_);
    if (next_gem_mmap_offset_ > uint64_t{INT64_MAX} - size) {
      return -ENOSPC;
    }
    uint32_t candidate = next_gem_handle_++;
    while (candidate == 0 || gem_entries_.count(candidate)) {
      candidate = next_gem_handle_++;
    }
    GemEntry entry{};
    entry.dmabuf_fd = std::move(backing);
    entry.sealed_ram = true;
    entry.drm_file_id = file->id;
    entry.size = size;
    entry.mmap_offset = next_gem_mmap_offset_;
    entry.alloc_flags = (request.domains & AMDGPU_GEM_DOMAIN_VRAM) ? KFD_IOC_ALLOC_MEM_FLAGS_VRAM
                                                                   : KFD_IOC_ALLOC_MEM_FLAGS_GTT;
    entry.export_gpu_id = (request.domains & AMDGPU_GEM_DOMAIN_VRAM) ? gpu->gpu_id : 0;
    entry.object = std::move(object);
    gem_entries_.emplace(candidate, std::move(entry));
    next_gem_mmap_offset_ += size;
    *handle = candidate;
    return 0;
  }

  /// @brief Retain BOs, enqueue IBs, and publish syncobj and userspace completion fences.
  int submit_drm_cs(const DrmFileToken &file, drm_amdgpu_cs *argument) {
    auto *driver = drm_file_simulated(file);
    if (!driver) {
      return -ENODEV;
    }
    std::shared_ptr<SyncobjFence> finished;
    // Keep queue identity stable through submission acceptance.
    std::lock_guard submission_lock(file->submission_mutex);
    std::optional<uint64_t> pending_queue;
    uint64_t sequence = 0;
    const auto request = argument->in;
    if (request.flags || request.bo_list_handle || !request.num_chunks ||
        request.num_chunks > 1024) {
      return -EINVAL;
    }
    std::vector<uint64_t> pointers;
    if (int rc = snapshot_user_array(request.chunks, request.num_chunks, pointers); rc) {
      return rc;
    }
    rocjitsu::amdgpu::Pm4Submission submission;
    std::vector<drm_amdgpu_cs_chunk_syncobj> inputs, outputs;
    std::vector<drm_amdgpu_bo_list_entry> buffers;
    std::optional<drm_amdgpu_cs_chunk_fence> user_fence;
    uint32_t engine = UINT32_MAX, ring = UINT32_MAX;
    for (uint64_t pointer : pointers) {
      std::vector<drm_amdgpu_cs_chunk> chunks;
      if (int rc = snapshot_user_array(pointer, 1, chunks); rc) {
        return rc;
      }
      const auto chunk = chunks[0];
      if (chunk.length_dw > (1u << 20)) {
        return -EINVAL;
      }
      std::vector<uint32_t> words;
      if (int rc = snapshot_user_array(chunk.chunk_data, chunk.length_dw, words); rc) {
        return rc;
      }
      const size_t bytes = words.size() * 4;
      switch (chunk.chunk_id) {
      case AMDGPU_CHUNK_ID_IB: {
        if (bytes != sizeof(drm_amdgpu_cs_chunk_ib)) {
          return -EINVAL;
        }
        drm_amdgpu_cs_chunk_ib ib;
        std::memcpy(&ib, words.data(), sizeof(ib));
        if ((ib.ip_type != AMDGPU_HW_IP_COMPUTE && ib.ip_type != AMDGPU_HW_IP_GFX) ||
            ib.ip_instance || ib.ring >= (ib.ip_type == AMDGPU_HW_IP_GFX ? 1u : 4u) ||
            !ib.ib_bytes || (ib.ib_bytes & 3) ||
            (ib.flags & ~(AMDGPU_IB_FLAG_PREAMBLE | AMDGPU_IB_FLAG_PREEMPT |
                          AMDGPU_IB_FLAG_TC_WB_NOT_INVALIDATE | AMDGPU_IB_FLAG_EMIT_MEM_SYNC |
                          AMDGPU_IB_FLAG_RESET_GDS_MAX_WAVE_ID))) {
          return -EINVAL;
        }
        if ((ib.flags & AMDGPU_IB_FLAG_RESET_GDS_MAX_WAVE_ID) &&
            !driver->supports_pm4_gds_wave_id_reset(file->render_minor)) {
          return -EINVAL;
        }
        if (engine != UINT32_MAX && (engine != ib.ip_type || ring != ib.ring)) {
          return -EINVAL;
        }
        submission.graphics_engine = ib.ip_type == AMDGPU_HW_IP_GFX;
        engine = ib.ip_type;
        ring = ib.ring;
        submission.buffers.push_back(
            {.address = ib.va_start,
             .dwords = ib.ib_bytes / 4,
             .reset_gds_wave_id = bool(ib.flags & AMDGPU_IB_FLAG_RESET_GDS_MAX_WAVE_ID)});
        break;
      }
      case AMDGPU_CHUNK_ID_FENCE: {
        if (bytes != sizeof(drm_amdgpu_cs_chunk_fence) || user_fence) {
          return -EINVAL;
        }
        user_fence.emplace();
        std::memcpy(&*user_fence, words.data(), sizeof(*user_fence));
        break;
      }
      case AMDGPU_CHUNK_ID_BO_HANDLES: {
        if (bytes != sizeof(drm_amdgpu_bo_list_in)) {
          return -EINVAL;
        }
        drm_amdgpu_bo_list_in list;
        std::memcpy(&list, words.data(), sizeof(list));
        if (list.bo_info_size != sizeof(drm_amdgpu_bo_list_entry)) {
          return -EINVAL;
        }
        if (int rc = snapshot_user_array(list.bo_info_ptr, list.bo_number, buffers); rc) {
          return rc;
        }
        break;
      }
      case AMDGPU_CHUNK_ID_SYNCOBJ_IN:
      case AMDGPU_CHUNK_ID_SYNCOBJ_OUT: {
        auto &target = chunk.chunk_id == AMDGPU_CHUNK_ID_SYNCOBJ_IN ? inputs : outputs;
        for (uint32_t handle : words) {
          target.push_back({handle, 0, 0});
        }
        break;
      }
      case AMDGPU_CHUNK_ID_SYNCOBJ_TIMELINE_WAIT:
      case AMDGPU_CHUNK_ID_SYNCOBJ_TIMELINE_SIGNAL: {
        if (bytes % sizeof(drm_amdgpu_cs_chunk_syncobj)) {
          return -EINVAL;
        }
        auto &target = chunk.chunk_id == AMDGPU_CHUNK_ID_SYNCOBJ_TIMELINE_WAIT ? inputs : outputs;
        for (size_t offset = 0; offset < bytes; offset += sizeof(drm_amdgpu_cs_chunk_syncobj)) {
          drm_amdgpu_cs_chunk_syncobj object;
          std::memcpy(&object, reinterpret_cast<uint8_t *>(words.data()) + offset, sizeof(object));
          if (object.flags & ~DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT) {
            return -EINVAL;
          }
          target.push_back(object);
        }
        break;
      }
      default:
        return -ENOTSUP;
      }
    }
    if (submission.buffers.empty()) {
      return -EINVAL;
    }
    struct Dependency {
      std::shared_ptr<SyncobjEntry> entry;
      std::shared_ptr<SyncobjFence> fence;
      uint64_t point;
    };
    std::vector<Dependency> dependencies;
    finished = std::make_shared<SyncobjFence>();
    auto retained = std::make_shared<GemSubmissionLease>();
    retained->context = this;
    for (const auto &buffer : buffers) {
      retained->handles.push_back(buffer.bo_handle);
    }
    if (user_fence) {
      retained->handles.push_back(user_fence->handle);
    }
    std::ranges::sort(retained->handles);
    retained->handles.erase(std::ranges::unique(retained->handles).begin(),
                            retained->handles.end());
    void *fence_address = nullptr;
    uint64_t queue_key;
    {
      std::lock_guard lock(fd_mutex_);
      if (!file->contexts.count(request.ctx_id)) {
        return -EINVAL;
      }
      for (auto handle : retained->handles) {
        auto it = gem_entries_.find(handle);
        if (it == gem_entries_.end() || it->second.handle_closed ||
            it->second.drm_file_id != file->id) {
          return -ENOENT;
        }
      }
      for (const auto &input : inputs) {
        auto entry = lookup_syncobj_locked(file, input.handle);
        if (!entry) {
          return -ENOENT;
        }
        auto fence = syncobj_fence_locked(*entry, input.point);
        if (!fence && !(input.flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT)) {
          return -EINVAL;
        }
        dependencies.push_back({entry, fence, input.point});
      }
      for (const auto &output : outputs) {
        if (!lookup_syncobj_locked(file, output.handle)) {
          return -ENOENT;
        }
      }
      if (user_fence) {
        auto it = gem_entries_.find(user_fence->handle);
        if (it == gem_entries_.end() || it->second.handle_closed ||
            it->second.drm_file_id != file->id || user_fence->offset % 8 || it->second.size < 8 ||
            user_fence->offset > it->second.size - 8) {
          return -EINVAL;
        }
        auto &gem = it->second;
        if (gem.cpu_ptr) {
          fence_address = static_cast<uint8_t *>(gem.cpu_ptr) + user_fence->offset;
        } else {
          // Retain only the fence page through GEM_CLOSE and rejected enqueue.
          // Token backing still needs a temporary full-BO shmat attachment.
          const size_t page = sysconf(_SC_PAGESIZE);
          const uint64_t offset = user_fence->offset / page * page;
          auto mapping_lock = rocjitsu::host_mapping_lock().lock_exclusive();
          void *mapping = gem.dmabuf_fd->use([&](int fd) {
            return rocjitsu::map_gem_backing(nullptr, page, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                                             offset);
          });
          if (mapping == MAP_FAILED) {
            return -errno;
          }
          retained->fence_view = mapping;
          retained->fence_view_size = page;
          fence_address = static_cast<uint8_t *>(mapping) + (user_fence->offset - offset);
        }
      }
      for (auto handle : retained->handles) {
        ++gem_entries_.at(handle).submission_refs;
      }
      retained->active = true;
      for (const auto &output : outputs) {
        auto entry = lookup_syncobj_locked(file, output.handle);
        if (output.point) {
          append_timeline_fence_locked(*entry, output.point, finished);
        } else {
          entry->timeline_fences.clear();
          entry->submitted_point = entry->signaled_point = 0;
          entry->binary_fence = finished;
        }
        entry->has_fence = true;
        entry->signaled = false;
      }
      const uint64_t key = (uint64_t{request.ctx_id} << 32) | (engine << 16) | ring;
      static std::atomic<uint64_t> next_queue_key{1};
      auto [it, inserted] = file->pm4_queues.try_emplace(key);
      auto &queue = it->second;
      if (inserted) {
        queue.key = next_queue_key.fetch_add(1, std::memory_order_relaxed);
      }
      queue_key = queue.key;
      // Reserve storage before acceptance, but publish the sequence and
      // retire history only after the command processor accepts the job.
      sequence = queue.next_sequence;
      queue.fences.emplace(sequence, finished);
      pending_queue = key;
    }
    submission.ready = [this, dependencies = std::move(dependencies)](
                           util::DiagnosticEmitter emit_error) mutable -> util::FailureOr<bool> {
      std::lock_guard lock(fd_mutex_);
      for (auto &dependency : dependencies) {
        if (!dependency.fence) {
          dependency.fence = syncobj_fence_locked(*dependency.entry, dependency.point);
        }
        if (dependency.fence && dependency.fence->is_failed()) {
          return emit_error.emit() << "PM4 submission dependency failed";
        }
        if (!dependency.fence || !dependency.fence->is_signaled()) {
          return false;
        }
      }
      return true;
    };
    submission.complete = [this, file, finished, fence_address, sequence, retained,
                           driver](bool success) {
      if (success && fence_address) {
        auto mapping_lock = rocjitsu::host_mapping_lock().lock_shared();
        success = rocjitsu::with_host_access_guard(
            [&] { std::memcpy(fence_address, &sequence, sizeof(sequence)); });
      }
      // The executing CP keeps its driver alive. Do not acquire a VM ownership
      // snapshot here: its last release must never join the engine from itself.
      retained->release(driver);
      if (success) {
        finished->signaled.store(true, std::memory_order_release);
      } else {
        finished->failed.store(true, std::memory_order_release);
      }
      notify_syncobj_waiters(file);
    };
    int result = driver->submit_pm4(file->render_minor, queue_key, std::move(submission));
    {
      std::lock_guard lock(fd_mutex_);
      // A concurrent final close may already have retired this file's queues.
      auto it = file->pm4_queues.find(*pending_queue);
      if (it != file->pm4_queues.end() && result) {
        it->second.fences.erase(sequence);
      } else if (it != file->pm4_queues.end()) {
        auto &queue = it->second;
        ++queue.next_sequence;
        // Rejected submissions must not evict accepted fence errors from
        // the bounded history or change WAIT_CS's latest sequence.
        while (queue.fences.size() > 64) {
          const auto &oldest = queue.fences.begin()->second;
          if (!oldest->is_signaled() && !oldest->is_failed()) {
            break;
          }
          queue.fences.erase(queue.fences.begin());
        }
      }
      pending_queue.reset();
    }
    if (result) {
      finished->failed.store(true, std::memory_order_release);
      notify_syncobj_waiters(file);
      return result;
    }
    argument->out.handle = sequence;
    notify_syncobj_waiters(file);
    return 0;
  }

  /// @brief Query a context/engine/ring submission fence using an absolute deadline.
  int wait_drm_cs(const DrmFileToken &file, drm_amdgpu_wait_cs *argument) {
    if (!file || !argument) {
      return -EINVAL;
    }
    const auto request = argument->in;
    if ((request.ip_type != AMDGPU_HW_IP_GFX && request.ip_type != AMDGPU_HW_IP_COMPUTE) ||
        request.ip_instance || request.ring >= (request.ip_type == AMDGPU_HW_IP_GFX ? 1u : 4u)) {
      return -EINVAL;
    }
    std::unique_lock lock(fd_mutex_);
    if (!file->contexts.count(request.ctx_id)) {
      return -EINVAL;
    }
    const uint64_t key = (uint64_t{request.ctx_id} << 32) | (request.ip_type << 16) | request.ring;
    const auto queue = file->pm4_queues.find(key);
    const uint64_t next = queue == file->pm4_queues.end() ? 1 : queue->second.next_sequence;
    const uint64_t sequence = request.handle == UINT64_MAX ? next - 1 : request.handle;
    if (sequence >= next) {
      return -EINVAL;
    }
    std::shared_ptr<SyncobjFence> fence;
    if (sequence && queue != file->pm4_queues.end()) {
      const auto it = queue->second.fences.find(sequence);
      if (it != queue->second.fences.end()) {
        fence = it->second;
      }
    }
    const auto finish = [&](bool busy) {
      std::memset(argument, 0, sizeof(*argument));
      argument->out.status = busy;
      return 0;
    };
    while (true) {
      const uint32_t generation = file->syncobj_generation.load(std::memory_order_acquire);
      if (fence && fence->is_failed()) {
        return -EIO;
      }
      if (!fence || fence->is_signaled()) {
        return finish(false);
      }
      timespec now{};
      if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        return -errno;
      }
      const uint64_t now_ns = static_cast<uint64_t>(now.tv_sec) * 1'000'000'000 + now.tv_nsec;
      if (request.timeout <= now_ns) {
        return finish(true);
      }
      const timespec deadline{static_cast<time_t>(request.timeout / 1'000'000'000),
                              static_cast<long>(request.timeout % 1'000'000'000)};
      lock.unlock();
      const long rc = futex_wait_until(file->syncobj_generation, generation,
                                       request.timeout == UINT64_MAX ? nullptr : &deadline);
      const int wait_errno = errno;
      lock.lock();
      if (rc == 0 || wait_errno == EAGAIN || wait_errno == ETIMEDOUT) {
        continue;
      }
      return -wait_errno;
    }
  }

  int gem_mmap_offset(const DrmFileToken &file, uint32_t handle, uint64_t *offset) {
    std::lock_guard lock(fd_mutex_);
    auto it = gem_entries_.find(handle);
    if (it == gem_entries_.end() || !file || it->second.handle_closed ||
        it->second.drm_file_id != file->id) {
      return -ENOENT;
    }
    if (it->second.mmap_offset == 0) {
      return -EINVAL;
    }
    *offset = it->second.mmap_offset;
    return 0;
  }

  /// @brief Get or set the UMD metadata libdrm stores on a GEM buffer.
  /// @details hsa_amd_vmem_handle_create imports the KFD dmabuf and then queries
  /// this. Rejecting the ioctl makes ROCr report the whole allocation as out of
  /// memory. The record belongs to the BO, so a PRIME import reads what the
  /// exporter set. A fresh buffer has an empty one.
  int gem_metadata(const DrmFileToken &file, drm_amdgpu_gem_metadata *args) {
    if (!args) {
      return -EINVAL;
    }
    std::lock_guard lock(fd_mutex_);
    auto it = gem_entries_.find(args->handle);
    if (it == gem_entries_.end() || !file || it->second.handle_closed ||
        it->second.drm_file_id != file->id) {
      return -ENOENT;
    }
    auto &gem = *it->second.object;
    if (args->op == AMDGPU_GEM_METADATA_OP_GET_METADATA) {
      args->data.flags = gem.metadata_flags;
      args->data.tiling_info = gem.tiling_info;
      args->data.data_size_bytes = gem.metadata_size;
      if (gem.metadata_size != 0) {
        std::memcpy(args->data.data, gem.metadata, gem.metadata_size);
      }
      return 0;
    }
    if (args->op != AMDGPU_GEM_METADATA_OP_SET_METADATA) {
      return -EINVAL;
    }
    if (args->data.data_size_bytes > sizeof(args->data.data)) {
      return -EINVAL;
    }
    gem.metadata_flags = args->data.flags;
    gem.tiling_info = args->data.tiling_info;
    gem.metadata_size = args->data.data_size_bytes;
    std::memset(gem.metadata, 0, sizeof(gem.metadata));
    if (gem.metadata_size != 0) {
      std::memcpy(gem.metadata, args->data.data, gem.metadata_size);
    }
    return 0;
  }

  /// @brief Answer libdrm's buffer-info query (DRM_AMDGPU_GEM_OP).
  /// @details amdgpu_bo_import reads the create info through a user pointer in
  /// value. hipIpcGetMemHandle imports the exported dmabuf and fails the whole
  /// call when this ioctl is rejected.
  int gem_op(const DrmFileToken &file, drm_amdgpu_gem_op *args) {
    if (!args) {
      return -EINVAL;
    }
    drm_amdgpu_gem_create_in info{};
    uint64_t user_pointer = 0;
    {
      std::lock_guard lock(fd_mutex_);
      auto it = gem_entries_.find(args->handle);
      if (it == gem_entries_.end() || !file || it->second.handle_closed ||
          it->second.drm_file_id != file->id) {
        return -ENOENT;
      }
      if (args->op == AMDGPU_GEM_OP_GET_GEM_CREATE_INFO) {
        if (args->value == 0) {
          return -EINVAL;
        }
        info = it->second.object->create_info;
        user_pointer = args->value;
      } else if (args->op == AMDGPU_GEM_OP_SET_PLACEMENT) {
        constexpr uint64_t domains =
            AMDGPU_GEM_DOMAIN_CPU | AMDGPU_GEM_DOMAIN_GTT | AMDGPU_GEM_DOMAIN_VRAM;
        if (args->value & ~domains) {
          return -EINVAL;
        }
        // The backing stays in host memory; the preferred domains are what
        // GET_GEM_CREATE_INFO reports.
        it->second.object->create_info.domains = args->value;
        return 0;
      } else {
        return -EINVAL;
      }
    }
    // value is a caller pointer. A raw copy faults the process; an ioctl returns EFAULT.
    iovec local{&info, sizeof(info)};
    iovec remote{reinterpret_cast<void *>(user_pointer), sizeof(info)};
    return process_vm_writev(getpid(), &local, 1, &remote, 1, 0) ==
                   static_cast<ssize_t>(sizeof(info))
               ? 0
               : -EFAULT;
  }

  /// @brief Map a live GEM handle's backing through its synthetic mmap offset.
  template <typename F>
  void *mmap_gem(const DrmFileToken &file, void *address, size_t size, int prot, int flags,
                 uint64_t offset, F &&with_mapping) {
    std::shared_ptr<PrivateDrmFd> backing;
    uint64_t relative = 0;
    {
      std::lock_guard lock(fd_mutex_);
      for (const auto &[handle, entry] : gem_entries_) {
        if (!file || entry.handle_closed || entry.drm_file_id != file->id || !entry.mmap_offset ||
            offset < entry.mmap_offset || offset - entry.mmap_offset >= entry.size) {
          continue;
        }
        relative = offset - entry.mmap_offset;
        if (!size || size > entry.size - relative) {
          break;
        }
        backing = entry.dmabuf_fd;
        break;
      }
    }
    if (!backing) {
      errno = EINVAL;
      return MAP_FAILED;
    }
    // The private fd survives a concurrent GEM_CLOSE. Finish the host syscall
    // outside fd_mutex_ so SVM publication can take the driver locks first.
    size_t extent = size;
    if (flags & MAP_FIXED) {
      const auto mapped =
          backing->use([&](int fd) { return rocjitsu::fixed_mapping_extent(size, flags, fd); });
      if (!mapped) {
        return MAP_FAILED;
      }
      extent = mapped->length;
    }
    return with_mapping(extent, [&] {
      return backing->use([&](int fd) {
        // A PRIME import maps its BO backing, not the synthetic DRM file used
        // to select it. Keep dump advice in the same host mapping lock scope
        // so a concurrent replacement cannot receive advice for this BO.
        void *mapped = rocjitsu::map_gem_backing(address, size, prot, flags, fd, relative);
        const int mmap_errno = errno;
        if (mapped != MAP_FAILED && rocjitsu::kmd::is_device_memory_backing(fd)) {
          real().madvise(mapped, size, MADV_DONTDUMP);
        }
        errno = mmap_errno;
        return mapped;
      });
    });
  }

  /// @brief Attach existing BO metadata to a newly created KFD dma-buf import.
  void retain_kfd_import_state(uint64_t handle, SimulatedKfd &driver) {
    struct stat st {};
    if (!driver.stat_import(handle, st)) {
      return;
    }
    std::lock_guard lock(fd_mutex_);
    (void)driver.retain_bo_state(st, shared_gem_object_locked(st));
  }

  /// @brief Record KFD alloc flags for an exported dmabuf fd (at EXPORT_DMABUF).
  /// @details The flags determine the GPU PTE MTYPE when the fd is later mapped via
  /// GEM_VA and must be captured at export time because the underlying allocation
  /// may be freed before the map. This is only a TRANSIENT fd→flags association,
  /// consumed by the next PRIME_FD_TO_HANDLE on the same fd (which folds the flags
  /// into a stable-handle GemEntry). To keep the fd key from going stale — a dmabuf
  /// fd closed without a PRIME, then recycled by the kernel for an unrelated file —
  /// Route retirement clears the record at close(fd), so a reused fd
  /// number can never inherit a previous export's MTYPE.
  [[nodiscard]] int track_gem_flags(ExportRelease &release, int dmabuf_fd, uint32_t alloc_flags,
                                    std::shared_ptr<GemObject> state = {}) {
    std::lock_guard lock(fd_mutex_);
    // Two independent exports can both predate the first PRIME tag.
    // Share the backing object now, including across distinct keeper tokens.
    struct stat st {};
    if (!state && rocjitsu::stat_memory_backing(dmabuf_fd, &st) == 0) {
      state = import_object_locked(st, alloc_flags);
    }
    struct stat file {};
    if (real().fstat_fn(dmabuf_fd, &file) != 0) {
      const int error = errno;
      real().close(dmabuf_fd);
      return -error;
    }
    const auto object = std::make_shared<GemExport>(FileIdentity{file.st_dev, file.st_ino},
                                                    alloc_flags, std::move(state));
    release.displaced = publish_route_locked(dmabuf_fd, {{}, {}, {}, object});
    return 0;
  }

  /// @brief Whether @p fd is a descriptor the interposer serves itself (a KFD, DRM or
  /// sync-file descriptor, or one of its private backing fds) and so cannot be a dma-buf.
  bool is_interposer_fd(int fd) {
    auto d = driver();
    if ((d && (fd == d->fd() || d->owns_fd(fd))) || rocjitsu::PrivateKfdFd::owns(fd) ||
        PrivateDrmFd::owns(fd)) {
      return true;
    }
    std::lock_guard lock(fd_mutex_);
    int error = 0;
    const auto file = dup_source_locked(fd, fd, error);
    return error || file.drm || file.sync || file.kfd;
  }

  /// @brief Mint a stable GEM handle for a prime-imported dmabuf (PRIME_FD_TO_HANDLE).
  /// @details Allocates a fresh monotonically-increasing handle (never fd-derived),
  /// consumes the transient EXPORT_DMABUF flags for @p dmabuf_fd (defaulting to 0 if
  /// PRIME arrives without a preceding EXPORT), records @p size and the owning DRM
  /// file, and returns the handle. Handle 0 is never minted, so callers may treat 0
  /// as "no handle".
  /// @returns The stable GEM handle (>= 1).
  uint32_t prime_import(int dmabuf_fd, const DrmFileToken &drm_file) {
    std::lock_guard lock(fd_mutex_);
    if (!drm_file) {
      return 0;
    }
    if (gem_entries_.size() == std::numeric_limits<uint32_t>::max()) {
      return 0;
    }
    PrivateDrmFd::PrimeSource src;
    auto backing_fd = PrivateDrmFd::duplicate(dmabuf_fd, &src);
    if (!backing_fd) {
      return 0;
    }
    const auto &st = src.st;
    const uint64_t size = st.st_size > 0 ? static_cast<uint64_t>(st.st_size) : 0;
    uint32_t alloc_flags = src.flags;
    bool flags_exported = src.policy == 1;
    const auto identity = src.identity;
    std::shared_ptr<GemExport> exported;
    if (auto it = gem_exports_.find(dmabuf_fd);
        it != gem_exports_.end() && identity && it->second->identity == identity) {
      exported = it->second;
      if (!flags_exported && exported->flags) {
        alloc_flags = *exported->flags;
        flags_exported = true;
      }
    }
    // Mint the next free handle. Skip 0 ("no handle") and any handle still live, so a
    // uint32 wrap after a very long-lived process cannot silently overwrite an
    // in-use entry (which would detach its PTEs from a future GEM_CLOSE).
    uint32_t handle = next_gem_handle_++;
    while (handle == 0 || gem_entries_.count(handle) != 0) {
      handle = next_gem_handle_++;
    }
    GemEntry &gem = gem_entries_[handle];
    gem = {};
    gem.dmabuf_fd = std::move(backing_fd);
    gem.export_gpu_id = src.gpu_id;
    // Repeated imports can map the same file bytes at different host addresses.
    // Only fresh GEM allocations qualify for disjoint parallel RAM accesses.
    gem.drm_file_id = drm_file->id;
    gem.size = size;
    gem.object = import_object_locked(st, alloc_flags);
    // ROCr's IPC export sets metadata through a handle it closes at once, with
    // its dmabuf fd, and the importer checks that metadata later.
    if (auto *drv = execution_simulator(drm_file->backend_lease.local().get())) {
      gem.object = drv->retain_bo_state(st, gem.object);
    }
    // The dmabuf fd is a reference to the buffer too: a KFD export has none of the
    // state a PRIME export retains, and the allocation may be freed while the fd lives.
    if (exported || file_identity(dmabuf_fd) == identity) {
      stamp_publication(dmabuf_fd);
      // Update the shared export, including any dup that captured only
      // KFD flags before this first import attached the buffer object.
      if (!exported) {
        exported = std::make_shared<GemExport>();
        exported->identity = identity;
        gem_exports_[dmabuf_fd] = exported;
      }
      exported->flags.reset();
      exported->object = gem.object;
    }
    if (gem.object->prime_access_mode < 0) {
      gem.object->prime_access_mode = src.access_mode;
    }
    // The first export or import fixes the buffer's flags; later imports of any
    // descriptor to it map with the same cache policy.
    if (flags_exported && !gem.object->has_alloc_flags) {
      gem.object->alloc_flags = alloc_flags;
      gem.object->has_alloc_flags = true;
    } else if (gem.object->has_alloc_flags) {
      alloc_flags = gem.object->alloc_flags;
    }
    gem.alloc_flags = alloc_flags;
    // hsaKmtMemoryGetCpuAddr follows a prime import with GEM_MMAP. A zero offset
    // is "no mapping" and that call fails the VMM handle create.
    const uint64_t map_bytes = (size + 4095) & ~uint64_t{4095};
    if (map_bytes != 0 && next_gem_mmap_offset_ <= uint64_t{INT64_MAX} - map_bytes) {
      gem.mmap_offset = next_gem_mmap_offset_;
      next_gem_mmap_offset_ += map_bytes;
    }
    return handle;
  }

  std::shared_ptr<GemObject> import_object_locked(const struct stat &st, uint32_t alloc_flags) {
    auto object = shared_gem_object_locked(st);
    if (!object) {
      // A buffer no GEM handle has seen, such as a KFD export, has no GEM_CREATE
      // request. Synthesize one from its size and domain.
      object = std::make_shared<GemObject>();
      object->device = st.st_dev;
      object->inode = st.st_ino;
      object->create_info.bo_size = st.st_size > 0 ? static_cast<uint64_t>(st.st_size) : 0;
      object->create_info.alignment = 4096;
      object->create_info.domains = (alloc_flags & KFD_IOC_ALLOC_MEM_FLAGS_VRAM)
                                        ? AMDGPU_GEM_DOMAIN_VRAM
                                        : AMDGPU_GEM_DOMAIN_GTT;
    }
    return object;
  }

  /// @brief Find the BO state of a live handle or open PRIME export backed by
  /// the file @p st describes.
  /// @returns The shared state, or null when neither uses that file.
  std::shared_ptr<GemObject> shared_gem_object_locked(const struct stat &st) const {
    const auto matches = [&st](const std::shared_ptr<GemObject> &object) {
      return object && object->inode != 0 && object->device == st.st_dev &&
             object->inode == st.st_ino;
    };
    for (const auto &[handle, entry] : gem_entries_) {
      if (matches(entry.object)) {
        return entry.object;
      }
    }
    for (const auto &[fd, exported] : gem_exports_) {
      if (matches(exported->object)) {
        return exported->object;
      }
    }
    // The installed file can outlive the source before its target route
    // is published. Include the original and any intermediate exports.
    for (const auto *watch = pending_sources_; watch; watch = watch->next) {
      if (watch->initial.gem && matches(watch->initial.gem->object)) {
        return watch->initial.gem->object;
      }
      for (const auto &saved : watch->files) {
        if (saved->file.gem && matches(saved->file.gem->object)) {
          return saved->file.gem->object;
        }
      }
    }
    return {};
  }

  /// @brief Turn a GEM handle back into a dma-buf fd (DRM_IOCTL_PRIME_HANDLE_TO_FD).
  /// @details hsa_amd_vmem_set_access exports the imported BO this way before it maps
  /// the VA. A fresh export honors DRM_RDWR; later exports keep the first public
  /// mode, including across import. The private BO alias remains read-write.
  /// The caller owns the returned fd.
  int prime_export(const DrmFileToken &file, uint32_t handle, uint32_t flags) {
    ExportRelease release;
    auto lifecycle = lock_fd_lifecycle();
    if (flags & ~(DRM_CLOEXEC | DRM_RDWR)) {
      return -EINVAL;
    }
    std::lock_guard lock(fd_mutex_);
    auto it = gem_entries_.find(handle);
    if (it == gem_entries_.end() || !file || it->second.handle_closed ||
        it->second.drm_file_id != file->id || !it->second.dmabuf_fd) {
      return -ENOENT;
    }
    const auto &entry = it->second;
    const auto &object = entry.object;
    const int access_mode = object->prime_access_mode >= 0
                                ? object->prime_access_mode
                                : ((flags & DRM_RDWR) ? O_RDWR : O_RDONLY);
    int exported = -1;
    int error = 0;
    entry.dmabuf_fd->use([&](int fd) {
      const int open_flags = access_mode | ((flags & DRM_CLOEXEC) ? O_CLOEXEC : 0);
      exported = rocjitsu::PrivateKfdFd::allocate_public(
          [&] { return rocjitsu::reopen_memory_backing(fd, open_flags); });
      error = errno;
      return exported;
    });
    if (exported < 0) {
      return error ? -error : -EBADF;
    }
    struct stat descriptor {};
    if (rocjitsu::retain_memory_backing_export_policy(exported, entry.alloc_flags,
                                                      entry.export_gpu_id) != 0 ||
        real().fstat_fn(exported, &descriptor) != 0) {
      error = errno;
      real().close(exported);
      return -error;
    }
    // Linux reuses an existing export's access mode, including after import.
    // Keep that public mode separate from our private read-write BO alias.
    object->prime_access_mode = access_mode;
    if (!object->has_alloc_flags) {
      object->alloc_flags = entry.alloc_flags;
      object->has_alloc_flags = true;
    }
    // The keeper can issue a distinct token inode for the public access mode.
    const auto record = std::make_shared<GemExport>(
        FileIdentity{descriptor.st_dev, descriptor.st_ino}, entry.alloc_flags, object);
    release.displaced = publish_route_locked(exported, {{}, {}, {}, record});
    return exported;
  }

  /// @brief Install or replace a resident mapping or sparse VA reservation.
  /// @details Serializes range bookkeeping, PTE updates and output timeline signals
  /// under fd_mutex_, so GEM_CLOSE cannot remove backing during an update. Resident
  /// mappings validate BO bounds and lazily mmap the retained dmabuf. The lock order
  /// fd_mutex_ -> driver page-table lock matches teardown_gem_entry_locked.
  /// @param replace Preserve existing tails outside the updated range. Reject
  /// overlap with other DRM files; without replacement, reject any overlap.
  /// @param publish_timeline Whether to publish the output timeline point.
  ///   AMDGPU_VM_DELAY_UPDATE suppresses publication, matching the kernel contract.
  /// @param prt Ignore the GEM handle and reserve VA in this DRM file without
  /// allocating backing or installing PTEs.
  /// @returns Zero on success, -ENOENT for an unknown resident handle, or another
  /// negative errno for an invalid request.
  [[nodiscard]] int gem_map(const DrmFileToken &file, uint32_t handle, uint64_t va_address,
                            uint64_t offset_in_bo, uint64_t map_size, bool replace,
                            bool publish_timeline = true, uint32_t timeline_handle = 0,
                            uint64_t timeline_point = 0, bool prt = false) {
    std::unique_lock lock(fd_mutex_);
    if (!file) {
      return -EBADF;
    }
    auto timeline = lookup_syncobj_locked(file, timeline_handle);
    if (timeline_handle != 0 && !timeline) {
      return -ENOENT;
    }
    auto *drv = drm_file_simulated(file);
    auto remote = file->backend_lease.remote();
    if (!drv && !remote) {
      return -ENODEV;
    }
    // The daemon RPC does not publish nonresident PRT ranges. Refuse before
    // a sparse update changes client intervals or evicts resident daemon PTEs.
    if (prt && remote) {
      return -EOPNOTSUPP;
    }
    auto it = gem_entries_.find(handle);
    if (!prt && (it == gem_entries_.end() || it->second.handle_closed ||
                 it->second.drm_file_id != file->id)) {
      return -ENOENT;
    }
    if (map_size == 0 || va_address > UINT64_MAX - map_size ||
        offset_in_bo > UINT64_MAX - map_size) {
      return -EINVAL;
    }
    if ((va_address | offset_in_bo | map_size) & 4095) {
      return -EINVAL;
    }
    GemEntry &gem = prt ? prt_entries_[file->id] : it->second;
    if (!prt && (gem.size == 0 || offset_in_bo > gem.size || map_size > gem.size - offset_in_bo)) {
      return -EINVAL;
    }
    const GemMapping range{va_address, map_size};
    // Handle the target VA range's current occupant. Independent DRM files have
    // private handle namespaces but currently share one simulated GPU page table,
    // so a foreign mapping must never be overwritten. REPLACE may evict only a
    // current holder from this DRM file; plain MAP rejects any current holder.
    const bool foreign_overlap = range_is_mapped_by_other_drm_file_locked(file->id, range);
    if (foreign_overlap) {
      // TODO: Give each independent DRM file its own simulated GPUVM. Until then,
      // permitting this overlap would overwrite the single shared page table and
      // let either file tear down the other's PTEs. Make the model limitation
      // visible instead of silently accepting or rejecting the update.
      util::Logger::warn("DRM files currently share one simulated GPUVM; rejecting overlapping "
                         "GEM_VA range at address ",
                         va_address);
      return -EINVAL;
    }
    if (!replace && range_is_mapped_locked(range)) {
      return -EINVAL;
    }
    if (!prt && drv && !gem.cpu_ptr) {
      // Keep the host mapping lock before the private fd lock, as in mmap_gem.
      auto mapping_lock = rocjitsu::host_mapping_lock().lock_exclusive();
      void *p = gem.dmabuf_fd->use([&](int fd) {
        return rocjitsu::map_gem_backing(nullptr, gem.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                                         0);
      });
      if (p == MAP_FAILED) {
        return -EINVAL;
      }
      gem.cpu_ptr = p;
    }
    auto va_transaction = drv ? drv->begin_gem_va_transaction() : nullptr;
    if (drv && !va_transaction) {
      return -ENODEV;
    }
    // Preflight before REPLACE evicts any old PTE or GEM interval. KFD may own
    // a resident translation or an active grant without a PTE at this VA.
    if (!prt) {
      if (const int preflight = drv ? va_transaction->preflight_map(va_address, map_size, file->id)
                                    : remote->gem_va_preflight(file->id, va_address, map_size);
          preflight != 0) {
        return preflight;
      }
    }
    const auto unmap = [&](uint64_t va, uint64_t size, uint64_t file_id) {
      return drv ? va_transaction->unmap(va, size, file_id)
                 : remote->gem_va_unmap(file_id, va, size) == 0;
    };
    // A remote resident REPLACE is committed by the daemon first. Its backing
    // can fail to map; evicting here would lose the original PTE on that error.
    const bool remote_replace = remote && replace && !prt;
    if (replace && !remote_replace &&
        !evict_range_locked(unmap, file->id, range,
                            /*allow_missing=*/true)) {
      return -EINVAL;
    }
    // Record which SimulatedKfd's page table receives these PTEs so GEM_CLOSE (or a
    // DRM-file-close reap) unmaps through the driver that installed them, never a
    // replacement one. Set the owner on the first mapping and keep it: all ranges of
    // one BO install into the same driver's page table. The local driver is created
    // at most once per process and never recreated after a shutdown request,
    // so the owner can never come to name a different driver; teardown additionally
    // compares it against the live driver before unmapping.
    if (gem.installed_vas.empty()) {
      gem.owner = drv;
      gem.remote_owner = remote;
      if (remote && gem.retirement.empty()) {
        gem.retirement.push_back(std::make_shared<RemoteUnmaps>());
      }
    } else {
      assert(gem.owner == drv && gem.remote_owner == remote &&
             "GEM ranges of one BO must share one owning driver");
    }
    void *host = !prt && drv ? static_cast<uint8_t *>(gem.cpu_ptr) + offset_in_bo : nullptr;
    // Install the PTEs while still holding fd_mutex_ so the range record and the
    // page-table state stay consistent against a concurrent teardown. gem_va_map
    // only returns false if the local process vanished mid-call; treat that as a
    // failed map (do not record the range) so GEM_VA reports the error rather than a
    // phantom success.
    if (!prt) {
      const int result =
          drv ? va_transaction->map(va_address, host, map_size, gem.alloc_flags, gem.sealed_ram,
                                    file->id)
              : remote->gem_va_map(
                    [backing = gem.dmabuf_fd](const auto &send) { return backing->use(send); },
                    file->id, va_address, offset_in_bo, map_size, gem.alloc_flags, replace);
      if (result != 0) {
        return result;
      }
    }
    if (remote_replace && !evict_range_locked([](uint64_t, uint64_t, uint64_t) { return true; },
                                              file->id, range, /*allow_missing=*/true)) {
      return -EINVAL;
    }
    gem.installed_vas.push_back(range);
    va_transaction.reset();
    if (prt) {
      publish_prt_locked(drv);
    }
    if (publish_timeline) {
      signal_syncobj_locked(timeline, timeline_point);
    }
    lock.unlock();
    if (publish_timeline && timeline) {
      notify_syncobj_waiters(file);
    }
    return 0;
  }

  /// @brief Remove an exact resident mapping or sparse VA reservation.
  /// @details Checks range ownership and updates bookkeeping and resident PTEs
  /// under fd_mutex_, using the same lock order as gem_map.
  /// @param prt Ignore the GEM handle and remove this DRM file's sparse reservation.
  /// @returns Zero on success, -ENOENT for an unknown handle or reservation owner,
  /// or another negative errno for an invalid request.
  [[nodiscard]] int gem_unmap(const DrmFileToken &file, uint32_t handle, uint64_t va_address,
                              uint64_t map_size, bool publish_timeline = true,
                              uint32_t timeline_handle = 0, uint64_t timeline_point = 0,
                              bool prt = false) {
    std::unique_lock lock(fd_mutex_);
    if (!file) {
      return -EBADF;
    }
    auto timeline = lookup_syncobj_locked(file, timeline_handle);
    if (timeline_handle != 0 && !timeline) {
      return -ENOENT;
    }
    auto *drv = drm_file_simulated(file);
    auto remote = file->backend_lease.remote();
    if (!drv && !remote) {
      return -ENODEV;
    }
    // The daemon RPC does not publish nonresident PRT ranges. Refuse before
    // a sparse update changes client intervals or evicts resident daemon PTEs.
    if (prt && remote) {
      return -EOPNOTSUPP;
    }
    auto it = gem_entries_.find(handle);
    auto prt_it = prt_entries_.find(file->id);
    if (prt ? prt_it == prt_entries_.end()
            : it == gem_entries_.end() || it->second.handle_closed ||
                  it->second.drm_file_id != file->id) {
      return -ENOENT;
    }
    GemEntry &gem = prt ? prt_it->second : it->second;
    const GemMapping range{va_address, map_size};
    if (std::ranges::find(gem.installed_vas, range) == gem.installed_vas.end()) {
      return -EINVAL; // This handle does not own the exact range — do not touch PTEs.
    }
    auto va_transaction = drv ? drv->begin_gem_va_transaction() : nullptr;
    if (drv && !va_transaction) {
      return -ENODEV;
    }
    if (!prt && !(drv ? va_transaction->unmap(va_address, map_size, file->id)
                      : remote->gem_va_unmap(file->id, va_address, map_size) == 0)) {
      return -EINVAL;
    }
    std::erase(gem.installed_vas, range);
    va_transaction.reset();
    if (prt) {
      publish_prt_locked(drv);
    }
    if (publish_timeline) {
      signal_syncobj_locked(timeline, timeline_point);
    }
    lock.unlock();
    if (publish_timeline && timeline) {
      notify_syncobj_waiters(file);
    }
    return 0;
  }

  /// @brief Clear a GEM_VA range from the GPU page table (CLEAR).
  /// @details CLEAR is handle-agnostic within one DRM file: it tears down every
  /// recorded range that OVERLAPS {va_address, map_size} in the calling file's
  /// namespace, updating the owning entries' bookkeeping so a later GEM_CLOSE does
  /// not double-unmap them.
  /// Fails if no recorded range overlaps (so the ioctl reports EINVAL instead of a
  /// phantom clear).
  /// @returns Zero when an overlapping range in the calling DRM-file namespace was
  ///   cleared, or a negative errno when no such range exists or the request fails.
  [[nodiscard]] int gem_clear(const DrmFileToken &file, uint64_t va_address, uint64_t map_size,
                              bool publish_timeline = true, uint32_t timeline_handle = 0,
                              uint64_t timeline_point = 0) {
    std::unique_lock lock(fd_mutex_);
    if (!file) {
      return -EBADF;
    }
    if (map_size == 0 || va_address > UINT64_MAX - map_size || ((va_address | map_size) & 4095)) {
      return -EINVAL;
    }
    auto timeline = lookup_syncobj_locked(file, timeline_handle);
    if (timeline_handle != 0 && !timeline) {
      return -ENOENT;
    }
    auto *drv = drm_file_simulated(file);
    auto remote = file->backend_lease.remote();
    if (!drv && !remote) {
      return -ENODEV;
    }
    auto va_transaction = drv ? drv->begin_gem_va_transaction() : nullptr;
    if (drv && !va_transaction) {
      return -ENODEV;
    }
    const auto unmap = [&](uint64_t va, uint64_t size, uint64_t file_id) {
      return drv ? va_transaction->unmap(va, size, file_id)
                 : remote->gem_va_unmap(file_id, va, size) == 0;
    };
    if (!evict_range_locked(unmap, file->id, GemMapping{va_address, map_size},
                            /*allow_missing=*/false)) {
      return -EINVAL;
    }
    va_transaction.reset();
    if (publish_timeline) {
      signal_syncobj_locked(timeline, timeline_point);
    }
    lock.unlock();
    if (publish_timeline && timeline) {
      notify_syncobj_waiters(file);
    }
    return 0;
  }

  /// @brief Reap GEM handles and sparse reservations owned by a closing DRM file.
  /// @details A well-behaved caller GEM_CLOSEs each handle, but a crash or leak can
  /// leave handles live; the DRM file close is their backstop, mirroring the kernel
  /// dropping a drm_file's GEM objects. Tears each entry's PTEs + host mmap down
  /// under fd_mutex_ before erasing, so no state escapes the lock.
  void reap_gem_for_drm_file(uint64_t drm_file_id) {
    std::lock_guard lock(fd_mutex_);
    if (auto prt = prt_entries_.find(drm_file_id); prt != prt_entries_.end()) {
      auto snapshot = driver();
      auto *active = dynamic_cast<SimulatedKfd *>(snapshot.get());
      bool publish = active && active == prt->second.owner;
      prt_entries_.erase(prt);
      if (publish) {
        publish_prt_locked(active);
      }
    }
    for (auto it = gem_entries_.begin(); it != gem_entries_.end();) {
      if (it->second.drm_file_id == drm_file_id) {
        it->second.handle_closed = true;
      }
      if (it->second.handle_closed && !it->second.submission_refs) {
        auto &gem = it->second;
        if (retirement_ && gem.remote_owner && !gem.installed_vas.empty()) {
          // The server pins the backing and checks the DRM file ID.
          // Retire client bookkeeping here, then send RPCs unlocked.
          auto &job = *gem.retirement.front();
          job.driver = std::move(gem.remote_owner);
          job.file = gem.drm_file_id;
          job.ranges = std::move(gem.installed_vas);
          retirement_->unmaps.splice(retirement_->unmaps.end(), gem.retirement);
        }
        teardown_gem_entry_locked(it->second);
        it = gem_entries_.erase(it);
      } else {
        ++it;
      }
    }
  }

  /// @brief Drop the GEM entry for a closing GEM handle (at DRM_IOCTL_GEM_CLOSE).
  /// @details Closing removes userspace access immediately. Submitted jobs retain
  /// the backing and GPU mappings until retirement; the last owner tears them down
  /// under fd_mutex_, before freeing their host mapping.
  int untrack_gem(const DrmFileToken &file, uint32_t handle) {
    std::lock_guard lock(fd_mutex_);
    if (!file) {
      return -EBADF;
    }
    auto it = gem_entries_.find(handle);
    if (it == gem_entries_.end() || it->second.handle_closed ||
        it->second.drm_file_id != file->id) {
      return -ENOENT;
    }
    it->second.handle_closed = true;
    if (!it->second.submission_refs) {
      teardown_gem_entry_locked(it->second);
      gem_entries_.erase(it);
    }
    return 0;
  }

  std::shared_ptr<LinuxKfd> get_or_create() {
    std::lock_guard lock(init_mutex_);
    return get_or_create_locked();
  }

  /// @brief get_or_create() with init_mutex_ already held by the caller.
  /// @details Split out so open_local() can hold one lock across creation AND the
  /// application's open(), which is what keeps the shutdown policy from retiring a
  /// backend in between.
  std::shared_ptr<LinuxKfd> get_or_create_locked() {
    backend_started_.store(true, std::memory_order_release);
    if (driver() == nullptr) {
      // Fail closed once process-exit shutdown has been requested: the local VM is
      // a one-shot per process. Recreating it after the finalizer ran would start
      // an engine no later close would ever retire (the DSO finalizer fires once),
      // reintroducing the live-engine-at-teardown condition this change removes —
      // and would leave stale generation-bound state (e.g. GemEntry::owner) from
      // the destroyed VM. A late sysfs/DRM probe therefore gets no local driver.
      if (shutdown_requested_) {
        util::Logger::debug_print("rocjitsu: local VM creation refused after shutdown request");
        return nullptr;
      }
      ConstructionScope construction_scope;
      // Config-path discovery mirrors load_dbt_guest_config_from_runtime_config()'s
      // reader precedence exactly, probing tiers in order and using the first whose
      // config_path handoff actually exists:
      //   1. the per-invocation directory (the launcher writes config_path there and
      //      exports $ROCJITSU_INVOCATION_DIR); invocation_runtime_dir() already
      //      collapses to the per-PID default when that env var is unset.
      //   2. this process's PID-scoped default — reached only when the env var is set
      //      but its config_path is absent/stale, matching the reader's tier 2 (a
      //      no-op duplicate of tier 1 when the env var is unset).
      //   3. the well-known $ROCJITSU_RUNTIME_DIR/config_path for a bare LD_PRELOAD
      //      client that sets no invocation dir. Without this fallback such a client's
      //      config is never found and hsa_init fails with OUT_OF_RESOURCES.
      // Probing tier 2 as well as tier 1 keeps the interposer's view consistent with
      // the reader's: an env var pointing at a dir without config_path must still find
      // a valid per-PID handoff instead of skipping straight to the well-known path.
      std::vector<std::string> cfg_candidates;
      cfg_candidates.push_back(invocation_runtime_dir() + "/config_path");
      cfg_candidates.push_back(rocjitsu::rpc_invocation_config_file_path(getpid()));
      cfg_candidates.push_back(rocjitsu::rpc_default_config_file_path());
      std::optional<rocjitsu::config::DbtRuntimeConfigHandoff> handoff;
      std::string tried_last;
      for (const auto &candidate : cfg_candidates) {
        if (candidate == tried_last) {
          continue; // Skip a duplicate tier (e.g. env unset collapses 1 and 2).
        }
        tried_last = candidate;
        int error = 0;
        handoff = child_config_handoff(candidate, error);
        if (error) {
          // A failed read does not authorize a lower-priority config.
          errno = error;
          return nullptr;
        }
        if (handoff) {
          break;
        }
      }
      if (!handoff) {
        util::Logger::debug_print("rocjitsu: no child config path");
        return nullptr;
      }

      rocjitsu::config::ConfigParseScope parse_scope;
      util::StringDiagnostic diagnostic;
      // Select the backend and create the VM from one protected snapshot.
      auto json = read_file_passthrough(handoff->config_path.c_str());
      if (json.failed()) {
        return nullptr;
      }
      auto maybe_dbt_guest = rocjitsu::config::parse_dbt_guest_config_from_handoff(
          *handoff, json.value(), diagnostic.emitter());
      if (maybe_dbt_guest.failed()) {
        util::Logger::warn("rocjitsu: failed to load child config: ", diagnostic.message());
        destroy_local_vm();
        return nullptr;
      }
      auto dbt_guest = std::move(maybe_dbt_guest.value());
      if (dbt_guest.enabled) {
        LinuxKfd *execution_driver = nullptr;
        const bool simulator_backend =
            dbt_guest.host.backend == rocjitsu::config::DbtExecutionBackend::Simulator;
        if (simulator_backend) {
          const std::string host_config_path = rocjitsu::config::resolve_dbt_host_config_path(
              handoff->config_path, dbt_guest.host.simulator_config_path);
          if (host_config_path != handoff->config_path) {
            json = read_file_passthrough(host_config_path.c_str());
          }
          if (json.failed() || !create_local_vm(host_config_path, json.value())) {
            return nullptr;
          }
          execution_driver = local_vm_->vm->driver();
          if (rocjitsu::config::validate_dbt_simulator_device_limits(
                  dbt_guest, local_vm_->loaded.device, diagnostic.emitter())
                  .failed()) {
            util::Logger::warn("rocjitsu: failed to load child config: ", diagnostic.message());
            destroy_local_vm();
            return nullptr;
          }
        }

        // The deleter captures local_vm_, so the guest is destroyed BEFORE the VM
        // whose bootstrap open it holds. That ordering is now a property of the
        // object graph rather than a rule two unwind paths have to follow.
        auto guest_driver =
            std::shared_ptr<GuestKfd>(new GuestKfd(std::move(dbt_guest), execution_driver),
                                      [vm = local_vm_](GuestKfd *g) { delete g; });
        if (!guest_driver->prepare_for_discovery()) {
          guest_driver.reset();
          destroy_local_vm();
          return nullptr;
        }
        auto driver = std::static_pointer_cast<LinuxKfd>(guest_driver);
        guest_driver_ = std::move(guest_driver);
        // Start the engine and wait for readiness BEFORE publishing, so no
        // concurrent interposed call can observe a driver whose components are
        // still starting (or whose startup will fail). On failure nothing was
        // published; destroy_local_vm() unpublishes (no-op) + frees, and
        // guest_driver_ is reset first because it owns the simulator bootstrap
        // open.
        if (simulator_backend && !start_local_vm()) {
          driver.reset();
          destroy_local_vm();
          return nullptr;
        }
        publish_local_driver_locked(driver);
        return driver;
      }

      if (!create_local_vm(handoff->config_path, json.value())) {
        return nullptr;
      }

#ifdef RJ_INTERPOSER_TEST_HOOKS
      if (on_kfd_start_for_testing) {
        on_kfd_start_for_testing(simulated_driver_alias()->fd(), kfd_start_arg_for_testing);
      }
#endif
      // Start the engine and wait for component startup to SUCCEED before
      // publishing active_driver_. Publishing earlier would let a concurrent
      // interposed call observe a half-started (or about-to-fail) device — the
      // race this branch removes. On failure nothing was published; destroy_local_vm
      // frees the VM.
      if (!start_local_vm()) {
        destroy_local_vm();
        return nullptr;
      }
      // The release-store pairs with acquire loads in driver()/initialized() so any
      // reader that observes the driver also observes all setup above.
      publish_local_driver_locked(simulated_driver_alias());
    }
    return driver();
  }

  /// @brief Read an entire file via the libc passthrough (real openat/read/
  /// close), retrying on EINTR.
  /// @details Used during driver construction where re-entering our interposed
  /// I/O path could recurse. Read errors (other than EINTR) are reported and
  /// return failure, distinct from a successfully read empty file.
  static util::FailureOr<std::string> read_file_passthrough(const char *path) {
    if (!real().ready()) {
      util::Logger::warn("rocjitsu: cannot read VM configuration: libc passthrough is unavailable");
      return util::Result::failure();
    }
    DeferCancellation guard;
    rocjitsu::PrivateKfdFd config(rocjitsu::PrivateKfdFd::Mode::Busy);
    int fd;
    do {
      fd = config.ensure([&] { return real().openat(AT_FDCWD, path, O_RDONLY | O_CLOEXEC, 0); });
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
      util::Logger::warn("rocjitsu: cannot open plugin configuration '", path,
                         "': ", std::strerror(errno));
      return util::Result::failure();
    }
#ifdef RJ_INTERPOSER_TEST_HOOKS
    test_fd_operation(fd);
#endif
    std::string out;
    char buf[4096] = {};
    for (;;) {
      ssize_t n = real().read(fd, buf, sizeof(buf));
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        util::Logger::warn("rocjitsu: read error on '", path, "': ", std::strerror(errno));
        return util::Result::failure();
      }
      if (n == 0) {
        break; // EOF.
      }
      out.append(buf, static_cast<size_t>(n));
    }
    return out;
  }

  static int fopen_flags_from_mode(const char *mode) {
    bool plus = std::strchr(mode, '+') != nullptr;
    switch (mode[0]) {
    case 'w':
      return (plus ? O_RDWR : O_WRONLY) | O_CREAT | O_TRUNC;
    case 'a':
      return (plus ? O_RDWR : O_WRONLY) | O_CREAT | O_APPEND;
    default:
      return plus ? O_RDWR : O_RDONLY;
    }
  }

private:
  /// @brief PID of the process that owns this context.
  /// @details Assigned in init() and when the child handler creates a fresh unused
  /// context. Kept unchanged after backend initialization and for vfork children,
  /// which share the parent's memory and must not modify its ownership marker.
  pid_t owner_pid_ = 0;
  /// @brief Monotonic flag set before starting either backend.
  /// @details The child handler samples this without touching inherited locks.
  std::atomic<bool> backend_started_{false};
  /// @brief st_rdev of the host's real /dev/kfd, or 0 if none exists.
  /// @details Immutable after init(). Used only by the forked-child classifier.
  dev_t host_kfd_rdev_ = 0;

  /// @brief True if the published local driver holds no app-facing KFD reference.
  /// @details Caller holds init_mutex_. This is a POLICY question (has the
  /// application finished with the device?), deliberately separate from the
  /// lifetime question (is anyone mid-call?), which active_driver_'s shared_ptr
  /// answers on its own. "Idle" means the driver's reference count is back to the
  /// baseline captured at publication, i.e. every reference the APPLICATION added
  /// is gone. Comparing against a captured baseline rather than a per-class
  /// constant keeps this backend-agnostic and keeps the VM-level fact "the local VM
  /// holds one bootstrap open" out of SimulatedKfd. A null or non-ref-tracking
  /// driver reports 0 and is idle.
  bool local_driver_is_idle_locked() {
    auto active_driver = driver();
    if (!active_driver) {
      return true;
    }
    // Synthetic DRM files are counted here too: each holds a real open reference on
    // the backend (DrmBackendLease), the same one a KFD descriptor holds, so this
    // single comparison covers both and needs no DRM-specific term.
    return active_driver->local_open_ref_count() <= local_open_ref_baseline_;
  }

  /// @brief Keep a VM that needs to distinguish success from interruption.
  bool local_vm_needs_exit_status_locked() const {
    if (!local_vm_) {
      return false;
    }
    const auto &machine = *local_vm_->vm;
    if (machine.statistics()) {
      return true;
    }
    if (!rocjitsu::config::linked_topology_provider().drain) {
      return false;
    }
    for (uint32_t gpu = 0; gpu < machine.num_socs(); ++gpu) {
      if (machine.soc(gpu)->uses_linked_topology()) {
        return true;
      }
    }
    return false;
  }

  /// @brief Tear the local backend down iff a shutdown was requested and no
  /// app-facing KFD reference remains. Caller holds init_mutex_.
  /// @details VMs with statistics or a provider drain remain owned until the late
  /// callback gets the actual exit status. Other backends use two steps,
  /// both under init_mutex_:
  ///
  ///   1. If not idle, return. The DSO finalizer reaches here while HIP/ROCr may
  ///      still hold KFD descriptors; their later closes call back in through
  ///      release_local_open() and complete the request then.
  ///   2. If idle, release any parked blocking call (begin_local_shutdown) so its
  ///      caller returns and drops its driver snapshot, then unpublish and drop our
  ///      references. Whoever holds the last snapshot runs the deleters.
  ///
  /// There is no post-decision re-check and nothing to roll back. retain_local_open()
  /// also runs under init_mutex_, so a racing dup either completes before this call
  /// (and the idle check sees its reference) or after it (and finds no published
  /// driver, failing closed). The decision is made once, under one lock.
  [[nodiscard]] DoomedLocalVm shutdown_local_vm_if_idle_locked() {
    DoomedLocalVm doomed;
    // Hardware DBT mode leaves local_vm_ == nullptr but still publishes
    // guest_driver_, so a guest-only backend must not be skipped here.
    if (!local_vm_ && !guest_driver_) {
      return doomed;
    }
    if (!local_driver_is_idle_locked()) {
      return doomed;
    }
    // Closing the last device descriptor does not establish successful process
    // completion. Keep both owners until finish_local_vm sees the exit status.
    // Returning close_status alone would wait for a still-owned VM.
    if (local_vm_needs_exit_status_locked()) {
      return doomed;
    }

    // Release any parked blocking call so its caller returns and drops the driver
    // snapshot that would otherwise keep the object alive past this point. Only the
    // driver can do this; closing an fd does not cancel an in-flight kernel wait.
    if (auto active_driver = driver()) {
      active_driver->begin_local_shutdown();
    }

    // Destroy the owners after releasing init_mutex_. The VM deleter joins
    // the engine and can re-enter the interposer. shutdown_requested_ keeps
    // another open from recreating the VM while the deleter runs.
    publish_driver(nullptr);
    doomed.guest = std::move(guest_driver_);
    doomed.vm = std::move(local_vm_);
    doomed.close_status = std::move(local_vm_close_status_);
    guest_driver_.reset();
    local_vm_.reset();
    return doomed;
  }

  /// @brief Owner of the local VM, or null when no local VM exists.
  /// @details A shared_ptr whose DELETER performs the entire engine teardown:
  /// request_vm_shutdown(), join the engine thread, rj_vm_destroy(). Teardown is
  /// therefore not a sequence anyone has to remember to run in order — it is what
  /// happens when the last reference goes away.
  std::shared_ptr<rj_vm_t> local_vm_;
  std::shared_ptr<std::atomic<int>> local_vm_close_status_;
#ifdef RJ_INTERPOSER_TEST_HOOKS
  std::atomic<bool> waiting_for_local_vm_close_{false};
#endif
  /// @brief VMs whose final close failed after the last shared owner retired.
  /// They remain live until a later local close or shutdown request retries them.
  std::atomic<rj_vm_t *> pending_vm_destroys_{nullptr};
  /// @brief Owner of the local VM engine loop; null when no local VM is running.
  /// @details Keep the native handle explicit so the fork child can abandon it
  /// without joining a thread that no longer exists there.
  std::optional<pthread_t> local_vm_thread_;
  /// @brief Set once the interposer DSO finalizer has requested process-exit
  /// shutdown; idle teardown waits for the exit status when statistics are enabled.
  bool shutdown_requested_ = false;
  /// @brief Reference count the published driver had before any application
  /// reference existed. Written by publish_local_driver_locked(), read by
  /// local_driver_is_idle_locked(); both under init_mutex_.
  uint32_t local_open_ref_baseline_ = 0;
  /// @brief Owner of the hardware/guest DBT driver, or null when unused.
  /// @details Its deleter captures local_vm_, so the guest is destroyed BEFORE the
  /// VM it borrows the simulator bootstrap open from. That ordering is expressed by
  /// the capture rather than by a comment two call sites have to honour.
  std::shared_ptr<GuestKfd> guest_driver_;
  /// @brief The published local driver, or null when none is active.
  /// @details Published under publish_mutex_, exactly like remote_ below, so a
  /// reader simply takes a lifetime-extending snapshot: whoever holds one keeps the
  /// object alive,
  /// and the last release destroys it. That removes the need for any lifetime lock
  /// on this pointer, and with it the whole class of "did every dereference remember
  /// to take the pin, exactly once, and never above init_mutex_?" bugs.
  ///
  /// For the simulator this is an ALIASING shared_ptr built on local_vm_: it shares
  /// the VM's control block but points at vm->driver(), so the SimulatedKfd cannot
  /// outlive, and does not need to be separately owned by, the VM that contains it.
  /// VirtualMachine keeps its plain unique_ptr and is untouched. For DBT the guest
  /// driver is published directly.
  std::shared_ptr<LinuxKfd> active_driver_;
  /// @brief Active daemon-mode remote driver, or nullptr in local mode.
  /// @details Read and written ONLY through `remote()` / `publish_remote()`, which
  /// hold `publish_mutex_`. Readers (`remote()`, `initialized()`,
  /// the AMDKFD ioctl fallback, the mmap path) each take a lifetime-extending
  /// snapshot: a racing `teardown_remote()` that publishes nullptr cannot free the
  /// object while another thread still holds a snapshot in
  /// `remote->ioctl()`/`remote->mmap()`. The object is destroyed by the last
  /// shared_ptr, not by a manual delete, so there is no use-after-free.
  ///
  /// `remote_mutex_` is the OUTER lock: both publishers (`get_or_create_remote()`
  /// and `teardown_remote_locked()`) hold it across the whole create+open or
  /// clear sequence, so a reader that holds it -- as
  /// `acquire_drm_backend_lease()` does -- is serialized against every write, not
  /// merely against a torn pointer.
  std::shared_ptr<RemoteDriver> remote_;
  /// @brief Leaf mutex guarding the two published backend pointers.
  /// @details Deliberately a mutex WE own rather than std::atomic<std::shared_ptr>.
  /// libstdc++ implements that with a process-wide pool of spinlocks keyed by
  /// address. Owning the lock keeps the publication path's synchronization visible
  /// and auditable here rather than hidden in a library-internal pool. Innermost in
  /// the lock order, held only for a pointer copy.
  mutable std::mutex publish_mutex_;
  /// @brief One reference per remote KFD descriptor or DRM lease.
  std::atomic<int> remote_open_refs_{0};

  std::mutex init_mutex_;
  std::mutex fd_mutex_;
  std::atomic<uint32_t> imported_syncobj_generation_{0};
  std::atomic<int> publishing_fd_{-1}; // one publisher under lifecycle
  /// See lock_fd_lifecycle() for the required lock order.
  std::mutex fd_lifecycle_mutex_;
  // Leaf lock. RemoteDriver can call fopen while holding its RPC lock,
  // so stream allocation must never take fd_lifecycle_mutex_ or fd_mutex_.
  std::mutex closing_mutex_;
  // Borrowed while the lifecycle lock is dropped for a public dup.
  SourceHistory *pending_sources_ = nullptr;
  inline static thread_local RemoteRetirement *retirement_ = nullptr;
  std::shared_ptr<RemoteUnmapper> unmapper_;
  // One stamp for the slot regardless of which table retains its metadata.
  std::unordered_map<int, Publication> publications_;
  std::atomic<uint64_t> fd_serial_{0};
  std::array<PendingClose *, 64> closing_fds_{};
  std::condition_variable fd_closed_;
  std::mutex remote_mutex_;
  std::unordered_map<int, std::string> sysfs_fds_;
  std::unordered_map<int, std::shared_ptr<SyncFile>> sync_file_fds_;
  std::unordered_map<int, DrmFileToken> drm_fds_;
  std::atomic<uint64_t> retired_render_routes_{0};
  uint64_t next_drm_file_id_ = 1;
  /// Each application open and dup owns one backend reference. A reservation
  /// or a displaced entry continues to own its reference outside this map.
  std::unordered_map<int, KfdFd> kfd_fds_;
  // Keep the simulator's shared identity through its last application close
  // so a reopen needs only one vacant slot. Protected by fd_lifecycle_mutex_.
  std::shared_ptr<PrivateDrmFd> local_event_;
  // Teardown holds both the lifecycle and fd table locks to exclude all probes.
  std::optional<EventFdProbe> event_probe_;
  // ROCR can enter close from a DSO finalizer after static destructors.
  // Keep the registry alive for exactly as long as the interposer tables.
  std::unordered_map<int, PrivateDrmFd *> private_drm_fds_;
  /// @brief Imported GEM buffer objects, keyed by a stable, minted GEM handle.
  /// @details The handle (never fd-derived) owns the mapping lifetime; entries live
  /// from PRIME_FD_TO_HANDLE until DRM_IOCTL_GEM_CLOSE, or until the owning DRM file
  /// closes (reap_gem_for_drm_file). Because handles are not recycled with fd numbers,
  /// a reused dmabuf fd can never collide with a still-live BO.
  std::unordered_map<uint32_t, GemEntry> gem_entries_;
  // Sparse VA reservations have no GEM handle or resident backing. Keep their
  // intervals per DRM file; allocating storage proportional to VA size defeats PRT.
  std::unordered_map<uint64_t, GemEntry> prt_entries_;
  /// @brief GEM mmap cursor, outside the KFD doorbell/queue offset namespace.
  uint64_t next_gem_mmap_offset_ = kGemMmapOffsetBase;
  /// @brief Next stable GEM handle to mint. Starts at 1 so 0 means "no handle".
  uint32_t next_gem_handle_ = 1;
  /// KFD exports keep pending allocation flags until PRIME import. A
  /// PRIME export keeps the BO alive across the last GEM handle close.
  std::unordered_map<int, std::shared_ptr<GemExport>> gem_exports_;

  /// @brief Tear down a GEM entry's GPU PTEs and host mapping. Caller holds
  /// fd_mutex_. Removes page-table ranges through the driver that installed them
  /// (owner), BEFORE munmapping cpu_ptr, so the page table never holds pointers
  /// into freed host memory. If that driver is no longer the active one, its page
  /// table is already gone with it, so the PTE removal is skipped (never applied to
  /// a different, replacement driver).
  void teardown_gem_entry_locked(GemEntry &gem, SimulatedKfd *executing_driver = nullptr) {
    // Completion runs on the engine. Other callers are application-side teardown
    // or VM destruction after the engine has joined, and may take a snapshot.
    auto snapshot = executing_driver ? std::shared_ptr<LinuxKfd>{} : driver();
    auto *active_driver =
        executing_driver ? executing_driver : dynamic_cast<SimulatedKfd *>(snapshot.get());
    if (gem.owner && gem.owner == active_driver) {
      // The owning driver is still active; remove its PTEs. gem_va_unmap only fails
      // if the local process already vanished, in which case the page table is gone
      // and there is nothing to remove — either way the range must not remain
      // recorded, so the return value is intentionally not actionable here.
      auto va_transaction = gem.owner->begin_gem_va_transaction();
      if (va_transaction) {
        for (const auto &r : gem.installed_vas) {
          (void)va_transaction->unmap(r.va_address, r.map_size, gem.drm_file_id);
        }
      }
    }
    if (gem.remote_owner) {
      for (const auto &range : gem.installed_vas) {
        (void)gem.remote_owner->gem_va_unmap(gem.drm_file_id, range.va_address, range.map_size);
      }
      gem.remote_owner.reset();
    }
    if (gem.cpu_ptr && gem.size) {
      auto mapping_lock = rocjitsu::host_mapping_lock().lock_exclusive();
      InterposerContext::real().munmap(gem.cpu_ptr, gem.size);
    }
    gem.cpu_ptr = nullptr;
    gem.installed_vas.clear();
    // Release our private dup of the backing dmabuf (taken in prime_import) now that
    // no lazy mmap can reference it. Close through the passthrough table so we don't
    // re-enter our own close() hook and its GEM/dup bookkeeping.
    gem.dmabuf_fd.reset();
  }

  void publish_prt_locked(SimulatedKfd *drv) {
    if (!drv) {
      return;
    }
    rocjitsu::amdgpu::PrtRanges ranges;
    for (const auto &[file, gem] : prt_entries_) {
      if (gem.owner == drv) {
        for (const auto &r : gem.installed_vas) {
          ranges.push_back({r.va_address, r.va_address + r.map_size});
        }
      }
    }
    drv->publish_prt_ranges(std::move(ranges));
  }

  /// @brief Remove only the intersection with a VA update, preserving both tails.
  /// @details PRT intervals carry no resident PTEs. Buffer intervals retain their
  /// existing host translations outside the update, including the original BO offset.
  /// Caller holds fd_mutex_. Return false if no range overlaps unless allow_missing,
  /// or if a resident unmap fails. Completed removals are not rolled back on failure.
  template <typename Unmap>
  [[nodiscard]] bool evict_range_locked(Unmap &&unmap, uint64_t drm_file_id,
                                        const GemMapping &range, bool allow_missing) {
    bool evicted_any = false;
    auto evict = [&](std::vector<GemMapping> &ranges, bool resident) {
      for (size_t i = 0; i < ranges.size();) {
        const auto old = ranges[i];
        if (!old.overlaps(range)) {
          ++i;
          continue;
        }
        const uint64_t begin = std::max(old.va_address, range.va_address);
        const uint64_t end =
            std::min(old.va_address + old.map_size, range.va_address + range.map_size);
        if (resident && !unmap(begin, end - begin, drm_file_id)) {
          return false;
        }
        ranges.erase(ranges.begin() + i);
        if (old.va_address < begin) {
          ranges.push_back({old.va_address, begin - old.va_address});
        }
        if (end < old.va_address + old.map_size) {
          ranges.push_back({end, old.va_address + old.map_size - end});
        }
        evicted_any = true;
      }
      return true;
    };
    for (auto &[handle, gem] : gem_entries_) {
      if (gem.drm_file_id == drm_file_id && !evict(gem.installed_vas, true)) {
        return false;
      }
    }
    auto prt = prt_entries_.find(drm_file_id);
    if (prt != prt_entries_.end()) {
      if (!evict(prt->second.installed_vas, false)) {
        return false;
      }
      if (auto *owner = prt->second.owner) {
        publish_prt_locked(owner);
      }
    }
    return evicted_any || allow_missing;
  }

  /// @brief Whether any GEM mapping or sparse reservation overlaps @p range in the shared
  /// simulated GPU page table. Caller holds fd_mutex_. Used by plain MAP to reject
  /// a map that would collide with an existing range's PTEs, regardless of which
  /// DRM file owns it.
  [[nodiscard]] bool range_is_mapped_locked(const GemMapping &range) const {
    for (const auto &[handle, gem] : gem_entries_) {
      for (const auto &existing : gem.installed_vas) {
        if (existing.overlaps(range)) {
          return true;
        }
      }
    }
    for (const auto &[file_id, gem] : prt_entries_) {
      for (const auto &existing : gem.installed_vas) {
        if (existing.overlaps(range)) {
          return true;
        }
      }
    }
    return false;
  }

  /// @brief Whether a GEM mapping or sparse reservation owned by a file other than @p drm_file_id
  /// overlaps @p range in the shared simulated GPU page table. Caller holds
  /// fd_mutex_. Used by REPLACE to reject a foreign collision before evicting any
  /// mapping owned by the caller.
  [[nodiscard]] bool range_is_mapped_by_other_drm_file_locked(uint64_t drm_file_id,
                                                              const GemMapping &range) const {
    for (const auto &[handle, gem] : gem_entries_) {
      if (gem.drm_file_id == drm_file_id) {
        continue;
      }
      for (const auto &existing : gem.installed_vas) {
        if (existing.overlaps(range)) {
          return true;
        }
      }
    }
    for (const auto &[file_id, gem] : prt_entries_) {
      if (file_id != drm_file_id) {
        for (const auto &existing : gem.installed_vas) {
          if (existing.overlaps(range)) {
            return true;
          }
        }
      }
    }
    return false;
  }

  /// @brief Process-lifetime immutable launch metadata.
  /// @details Stored outside this context so the child can preserve its pointer
  /// when reconstructing unused state without copying or destroying the string.
  const std::string *invocation_runtime_dir_ = nullptr;

  alignas(16) static uint8_t storage_[];
};

// Storage for the singleton is explicitly shut down (rj_interposer_shutdown →
// request_local_vm_shutdown, or finish_local_vm when the process exit status
// matters) but never destructed. Aligned raw storage keeps interposed libc entry
// points from reaching a destroyed context during late process teardown, while
// shutdown still gives the local VM engine thread a bounded, joined lifetime.
alignas(16) uint8_t InterposerContext::storage_[sizeof(InterposerContext)];
InterposerContext &InterposerContext::ctx =
    *reinterpret_cast<InterposerContext *>(InterposerContext::storage_);

__attribute__((constructor)) static void init_interposer() {
  InterposerContext::init();
  // The interposer installs process-lifetime callbacks, including signal handlers
  // and on_exit, which cannot follow a client's dlclose. Retain their code and
  // state even when a C API client loads the default library with RTLD_LOCAL.
  // Unloadable embedding builds omit this interposer entirely.
  Dl_info self{};
  if (!::dladdr(reinterpret_cast<void *>(&init_interposer), &self)) {
    util::Logger::warn("cannot locate the interposer for process-exit finalization");
    return;
  }
  void *pinned = ::dlopen(self.dli_fname, RTLD_NOW | RTLD_NOLOAD | RTLD_NODELETE);
  if (!pinned) {
    util::Logger::warn("cannot retain the interposer for process-exit finalization");
    return;
  }
  ::dlclose(pinned);
  // Startup-loaded DSO constructors run before glibc registers rtld_fini.
  // on_exit has no DSO association, unlike atexit/__cxa_atexit, so this callback
  // survives our early DSO finalizer and, for preloaded execution, runs after
  // HIP/ROCr finalization.
  if (::on_exit(
          [](int status, void *) {
            if (InterposerContext::ctx.owned_by_current_process()) {
              InterposerContext::ctx.finish_local_vm(status);
            }
          },
          nullptr) != 0) {
    util::Logger::warn("cannot register local VM process-exit finalizer");
  }
}

} // namespace

namespace {
// Linux UAPI defines MREMAP_DONTUNMAP as 4, but older libc headers omit it.
constexpr int kMremapDontunmapFlag = 4;
#ifdef MREMAP_DONTUNMAP
static_assert(MREMAP_DONTUNMAP == kMremapDontunmapFlag);
#endif

/// @brief Run a bare mapping syscall with the layout held still.
///
/// @details An emulated atomic holds a raw pointer across a writability check
/// and the modify, so the layout must not change under it. Only the bare
/// syscall is covered: the driver's own mapping paths re-enter the memory model
/// and take its VMID lock, and the emulated atomic reaches this lock while
/// already holding that one, so widening the region would invert them.
/// @pre The caller owns the interposer state. A child that inherited an active
/// backend must not reach this: the lock's holder may not have survived fork.
/// Children of an unused context get a fresh lock in the atfork handler.
template <typename F> auto with_host_mapping_held(F &&syscall) {
  // Allow exit between bounded waits for a competing writer. Once
  // admitted, drain the readers and arm cleanup before unmasking.
  DeferredSignals acquiring;
  for (;;) {
    acquiring.block();
    rocjitsu::HostMappingLock::UpdateGuard lock(rocjitsu::host_mapping_lock(),
                                                std::chrono::milliseconds(10));
    if (!lock.owns_lock()) {
      acquiring.restore();
      continue;
    }
    auto unlock = [&] {
      lock.unlock();
      locked_syscall = 0;
    };
    decltype(syscall()) result;
    rocjitsu::with_exit_cleanup(unlock, [&] {
      locked_syscall = 1;
      acquiring.restore();
      result = syscall();
      acquiring.block();
    });
    unlock();
    acquiring.restore();
    return result;
  }
}

void discard_unreturned_snapshot(int fd, FileIdentity identity) {
  if (fd < 0) {
    return;
  }
  auto &ctx = InterposerContext::ctx;
  auto lock = ctx.lock_fd_lifecycle();
  // A public close may already be registered but still waiting
  // to detach. Let it finish before deciding if we own this slot.
  if (ctx.wait_for_fds(lock, fd)) {
    rocjitsu::PrivateKfdFd::discard_if(
        fd, [&] { return rocjitsu::PrivateKfdFd::snapshot_identity(fd) == identity; });
  }
}

#ifdef __GLIBC__
void dispose_stream(FILE *stream) {
  // No application has received this read-only FILE. Dispose of it
  // independently of its slot, which a redirect may already own.
  // As for a detached standard stream, -1 skips glibc file cleanup.
  stream->_fileno = std::numeric_limits<int>::max();
  InterposerContext::real().fclose(stream);
}
#endif

void discard_unreturned_snapshot(FILE *stream, FileIdentity identity) {
  if (!stream) {
    return;
  }
  const int fd = fileno(stream);
#ifdef __GLIBC__
  dispose_stream(stream);
  discard_unreturned_snapshot(fd, identity);
#else
  auto &ctx = InterposerContext::ctx;
  auto lock = ctx.lock_fd_lifecycle();
  if (ctx.wait_for_fds(lock, fd) && rocjitsu::PrivateKfdFd::snapshot_identity(fd) == identity) {
    InterposerContext::real().fclose(stream);
  }
#endif
}

std::shared_ptr<LinuxKfd> snapshot_local_driver() { return InterposerContext::ctx.driver(); }

// Hugetlb VMAs can replace more than the base-page-rounded request. Transparent
// huge pages still have base-page mapping granularity. On x86-64 the smallest
// hugetlb mapping is 2 MiB, and its start must be aligned to that size.
static bool may_start_hugetlb(uintptr_t address) {
#if defined(__x86_64__)
  return address % (2 * 1024 * 1024) == 0;
#else
  return address % (2 * static_cast<size_t>(::getpagesize())) == 0;
#endif
}

template <typename Result, typename F>
Result with_svm_host_vma_update(std::span<const std::pair<uint64_t, uint64_t>> ranges,
                                Result failure, F &&syscall,
                                const rocjitsu::RemoteDriver::HostRemap *remap = nullptr) {
  DeferredSignals signals;
  const auto invoke = [&] { return syscall(signals); };
  signals.block();
  auto remote = InterposerContext::ctx.remote();
  auto local = InterposerContext::ctx.driver();
  if (!local && !remote) {
    signals.restore();
    return with_host_mapping_held(invoke);
  }
  // Only the forwarded syscall may deliver SIGSYS while driver
  // locks are held. Leave policy reconciliation and teardown masked.
  Result result = failure;
  const auto bare_mapping_change = [&] {
    result = with_host_mapping_held(invoke);
    return result != failure;
  };
  // Borrow the callbacks. Forced exit may skip the destructors of
  // std::function temporaries, so they must not own heap storage.
  const auto apply_local = [&] {
    local->run_host_vma_replacement(ranges, std::cref(bare_mapping_change));
    return result != failure;
  };
  auto finish = [&] {
    local.reset();
    remote.reset();
  };
  rocjitsu::with_native_cleanup(finish, [&] {
    if (remote && local) {
      // Both policies observe one syscall while the RPC writer is held.
      remote->run_host_vma_replacement(ranges, std::cref(apply_local), remap);
    } else if (remote) {
      remote->run_host_vma_replacement(ranges, std::cref(bare_mapping_change), remap);
    } else {
      apply_local();
    }
  });
  signals.restore();
  return result;
}

void *mmap_local_driver(const std::shared_ptr<LinuxKfd> &driver, void *addr, size_t length,
                        int prot, int flags, off_t offset) {
  if (!(flags & MAP_FIXED) || !addr) {
    return driver->mmap(addr, length, prot, flags, offset);
  }
  auto remote = InterposerContext::ctx.remote();
  if (!remote) {
    return driver->mmap(addr, length, prot, flags, offset);
  }
  const std::array replaced{
      std::pair{reinterpret_cast<uint64_t>(addr), static_cast<uint64_t>(length)}};
  void *mapped = MAP_FAILED;
  bool changed = false;
  remote->run_host_vma_replacement(replaced, [&] {
    mapped = driver->mmap_observing_host_vma_change(addr, length, prot, flags, offset,
                                                    [&] { changed = true; });
    return changed;
  });
  return mapped;
}

int munmap_local_driver(const std::shared_ptr<LinuxKfd> &driver, void *addr, size_t length,
                        const std::shared_ptr<RemoteDriver> &remote) {
  if (!remote) {
    return driver->munmap(addr, length);
  }
  const std::array replaced{
      std::pair{reinterpret_cast<uint64_t>(addr), static_cast<uint64_t>(length)}};
  int result = -ENOENT;
  bool changed = false;
  remote->run_host_vma_replacement(replaced, [&] {
    result = driver->munmap_observing_host_vma_change(addr, length, [&] { changed = true; });
    return changed;
  });
  return result;
}
} // namespace

extern "C" {

RJ_INTERPOSER_EXPORT off_t lseek(int fd, off_t offset, int whence) {
  auto real = rocjitsu::libc_passthrough().lseek_fn;
  if (!real) {
    real = util::lookup_symbol<decltype(real)>(RTLD_NEXT, "lseek");
  }
  if (!real) {
    errno = ENOSYS;
    return -1;
  }
  off_t result = real(fd, offset, whence);
  if (result == -1 && errno == ESPIPE && !locked_syscall &&
      !rocjitsu::seek_memory_backing_token(fd, offset, whence, result)) {
    errno = ESPIPE;
  }
  return result;
}

RJ_INTERPOSER_EXPORT off64_t lseek64(int fd, off64_t offset, int whence) {
  auto real = rocjitsu::libc_passthrough().lseek64_fn;
  if (!real) {
    real = util::lookup_symbol<decltype(real)>(RTLD_NEXT, "lseek64");
  }
  if (!real) {
    errno = ENOSYS;
    return -1;
  }
  const off64_t result = real(fd, offset, whence);
  if (result == -1 && errno == ESPIPE && !locked_syscall) {
    off_t token_result;
    if (rocjitsu::seek_memory_backing_token(fd, offset, whence, token_result)) {
      return token_result;
    }
    errno = ESPIPE;
  }
  return result;
}

#ifdef RJ_INTERPOSER_TEST_HOOKS
// Simulate a slow native factory under the registry. A real FIFO
// probe waits for input only after it has released this lock.
RJ_INTERPOSER_EXPORT int rj_interposer_test_block_registry(const char *path) {
  const auto open = [&] {
    return static_cast<int>(syscall(SYS_openat, AT_FDCWD, path, O_RDONLY | O_CLOEXEC, 0));
  };
  return rocjitsu::PrivateKfdFd::observe(open, [](int) { return 0; }, true).value_or(EMFILE);
}

RJ_INTERPOSER_EXPORT void rj_interposer_test_hold_mappings(void (*hold)(void *), void *arg) {
  auto lock = rocjitsu::host_mapping_lock().lock_exclusive();
  hold(arg);
}

RJ_INTERPOSER_EXPORT void rj_interposer_test_hold_shared_mappings(void (*hold)(void *), void *arg) {
  auto lock = rocjitsu::host_mapping_lock().lock_shared();
  hold(arg);
}

RJ_INTERPOSER_EXPORT void rj_interposer_test_borrowed(void (*hook)(int, void *), void *arg) {
  borrow_hook = hook;
  borrow_arg = arg;
}

static thread_local void (*preflight_hook)(bool (*)(), void *) = nullptr;
static thread_local void *preflight_arg = nullptr;

RJ_INTERPOSER_EXPORT void rj_interposer_test_next_remap(void (*hook)(bool (*)(), void *),
                                                        void *arg) {
  preflight_hook = hook;
  preflight_arg = arg;
}

RJ_INTERPOSER_EXPORT bool rj_interposer_test_owns_context() {
  return InterposerContext::ctx.owned_by_current_process();
}

RJ_INTERPOSER_EXPORT void rj_interposer_test_next_fd(void (*hook)(int, void *), void *arg) {
  fd_hook = hook;
  fd_hook_arg = arg;
}

RJ_INTERPOSER_EXPORT void rj_interposer_test_next_stat(void (*hook)(int, void *), void *arg) {
  stat_hook = hook;
  stat_hook_arg = arg;
}

RJ_INTERPOSER_EXPORT void rj_interposer_test_locked_dup(void (*hook)(int)) {
  locked_dup_hook = hook;
}

// Pause before a private factory hands its raw result to the registry.
RJ_INTERPOSER_EXPORT int rj_interposer_test_private_acquisition(void (*hook)(int, void *),
                                                                void *arg) {
  rocjitsu::PrivateKfdFd owner;
  return owner.ensure([&] {
    test_fd_operation(-1);
    const int fd = static_cast<int>(syscall(SYS_memfd_create, "acquisition", MFD_CLOEXEC));
    hook(fd, arg);
    return fd;
  });
}

RJ_INTERPOSER_EXPORT int rj_interposer_test_fail_next_alias_close_writeback() {
  if (!InterposerContext::ctx.owned_by_current_process()) {
    return -ECHILD;
  }
  auto driver = InterposerContext::ctx.driver();
  auto *simulated = dynamic_cast<SimulatedKfd *>(driver.get());
  if (!simulated) {
    return -ENODEV;
  }
  simulated->fail_next_alias_close_writeback_for_testing();
  return 0;
}

RJ_INTERPOSER_EXPORT void rj_interposer_test_request_local_shutdown() {
  if (InterposerContext::ctx.owned_by_current_process()) {
    InterposerContext::ctx.request_local_vm_shutdown();
  }
}

RJ_INTERPOSER_EXPORT int rj_interposer_test_has_pending_vm() {
  return InterposerContext::ctx.has_failed_local_vm() ? 1 : 0;
}

RJ_INTERPOSER_EXPORT int rj_interposer_test_canonical_alias_count() {
  auto driver = InterposerContext::ctx.driver();
  auto *simulated = dynamic_cast<SimulatedKfd *>(driver.get());
  if (!simulated) {
    return -ENODEV;
  }
  auto process = simulated->find_process(simulated->local_process_id());
  return process ? static_cast<int>(process->gpu_canonical_alias_snapshot()->size()) : -ESRCH;
}

RJ_INTERPOSER_EXPORT int rj_interposer_test_gpu_access(uint32_t gpu_id, uint64_t address,
                                                       size_t size) {
  auto driver = InterposerContext::ctx.driver();
  auto *simulated = dynamic_cast<SimulatedKfd *>(driver.get());
  if (!simulated) {
    return -ENODEV;
  }
  auto process = simulated->find_process(simulated->local_process_id());
  return process ? static_cast<int>(process->gpu_access_grant(gpu_id, address, size).allowed)
                 : -ESRCH;
}

RJ_INTERPOSER_EXPORT int rj_interposer_test_remote_mtype(uint64_t address) {
  auto remote = InterposerContext::ctx.remote();
  return remote ? remote->query_mtype_for_testing(address) : -ENODEV;
}

RJ_INTERPOSER_EXPORT void rj_interposer_test_on_kfd_start(void (*fn)(int, void *), void *arg) {
  InterposerContext::ctx.on_kfd_start_for_testing = fn;
  InterposerContext::ctx.kfd_start_arg_for_testing = arg;
}

RJ_INTERPOSER_EXPORT int rj_interposer_test_execution_fd() {
  auto driver = InterposerContext::ctx.driver();
  auto *sim = execution_simulator(driver.get());
  return sim ? sim->fd() : -1;
}

RJ_INTERPOSER_EXPORT int rj_interposer_test_local_ref_count() {
  auto driver = InterposerContext::ctx.driver();
  return driver ? static_cast<int>(driver->local_open_ref_count()) : -ENODEV;
}

RJ_INTERPOSER_EXPORT void *rj_interposer_test_hold_local_driver_snapshot() {
  if (!InterposerContext::ctx.owned_by_current_process()) {
    return nullptr;
  }
  auto driver = InterposerContext::ctx.driver();
  return driver ? new (std::nothrow) std::shared_ptr<LinuxKfd>(std::move(driver)) : nullptr;
}

RJ_INTERPOSER_EXPORT void rj_interposer_test_release_local_driver_snapshot(void *snapshot) {
  delete static_cast<std::shared_ptr<LinuxKfd> *>(snapshot);
}

RJ_INTERPOSER_EXPORT int rj_interposer_test_waiting_for_local_vm_close() {
  return InterposerContext::ctx.waiting_for_local_vm_close_for_testing() ? 1 : 0;
}
#endif

static std::string redirect_sysfs_path(const char *path);
static std::string redirect_sys_dev_char(const char *path);
static std::optional<Sysfs::GpuInfo> interposer_gpu_info(uint32_t render_minor);
static std::optional<dev_t> synthetic_alias_for_host_drm(dev_t device);
static std::optional<Sysfs::GpuInfo>
interposer_gpu_info_for(const InterposerContext::DrmFileToken &file);

struct SyntheticDrmOpenResult {
  bool handled = false;
  int fd = -1;
};

bool parse_render_minor_suffix(const char *first, const char *last, uint32_t *render_minor) {
  uint32_t parsed = 0;
  auto result = std::from_chars(first, last, parsed);
  if (result.ec != std::errc{} || result.ptr != last) {
    return false;
  }
  *render_minor = parsed;
  return true;
}

bool render_minor_from_drm_node_path(const char *raw_path, const char *drm_base,
                                     uint32_t *render_minor) {
  std::string_view path(raw_path);
  static constexpr std::string_view kRealRenderPrefix = "/dev/dri/renderD";
  if (path.starts_with(kRealRenderPrefix)) {
    return parse_render_minor_suffix(path.data() + kRealRenderPrefix.size(),
                                     path.data() + path.size(), render_minor);
  }

  if (!drm_base || drm_base[0] == '\0') {
    return false;
  }

  std::string redirected_render_prefix = std::string(drm_base) + "/dev_dri/renderD";
  if (!path.starts_with(redirected_render_prefix)) {
    return false;
  }
  return parse_render_minor_suffix(path.data() + redirected_render_prefix.size(),
                                   path.data() + path.size(), render_minor);
}

static SyntheticDrmOpenResult open_synthetic_drm_fd(const char *path) {
  if (!path) {
    return {};
  }

  std::string_view path_view(path);
  if (!path_view.starts_with("/dev/dri/renderD") &&
      path_view.find("/dev_dri/renderD") == std::string_view::npos) {
    return {};
  }

  pthread_testcancel();
  DeferCancellation guard;
  if (!InterposerContext::ctx.initialized()) {
    InterposerContext::ctx.get_or_create();
  }

  // The render lease below determines availability even when a fixed dup
  // has displaced the simulator's private KFD descriptor.
  uint32_t render_minor = 0;
  {
    std::string drm_base;
    if (auto drv = InterposerContext::ctx.driver()) {
      drm_base = drv->drm_path();
    } else {
      drm_base = InterposerContext::ctx.remote_drm_path();
    }

    // HIP/libdrm may open the generated dev_dri node after following redirected
    // sysfs metadata instead of opening the literal /dev/dri/renderD* path.
    // Treat both path forms as the same synthetic DRM render node.
    if (!render_minor_from_drm_node_path(path, drm_base.c_str(), &render_minor)) {
      return {};
    }
  }

  // Acquire the operational lease BEFORE creating the fd. The retain and the
  // shutdown decision share init_mutex_, so the backend cannot be retired between
  // "who serves this node?" and the reference that answers it — the window the raw
  // snapshot left open.
  auto backend_lease = InterposerContext::ctx.acquire_drm_backend_lease(render_minor);
  if (!backend_lease) {
    // Only a known hardware guest may pass a render open to the host.
    auto driver = InterposerContext::ctx.driver();
    if (driver && !execution_simulator(driver.get())) {
      return {};
    }
    errno = ENODEV;
    return {true, -1};
  }

  // Descriptor identity is tracked explicitly; moving it to a high number only
  // forces the host to grow its descriptor table after threads have started.
  int drm_fd;
  InterposerContext::DisplacedFd displaced;
  {
    auto &ctx = InterposerContext::ctx;
    auto lifecycle = ctx.lock_fd_lifecycle();
    drm_fd = rocjitsu::PrivateKfdFd::allocate_public(
        [] { return rocjitsu::create_scratch_fd("rocjitsu_drm"); });
    if (drm_fd < 0) {
      return {true, -1};
    }
    const auto identity = file_identity(drm_fd);
    if (!identity) {
      const int error = errno;
      ctx.real().close(drm_fd);
      lifecycle.unlock();
      backend_lease.release();
      errno = error;
      return {true, -1};
    }
    displaced = ctx.publish_fd(drm_fd, std::nullopt);
    ctx.track_drm(drm_fd, render_minor, *identity, backend_lease);
  }
  InterposerContext::ctx.reconcile_dup_target(std::move(displaced));
  return {true, drm_fd};
}

/// @brief True if @p st describes a device rocJITsu emulates.
/// @details Pure identity: the host KFD's recorded st_rdev, or DRM's fixed major.
/// No pathname inspection at all -- a name can lie (a chained alias, a dirfd-relative
/// spelling, or an unrelated node whose name merely contains "kfd"), a dev_t cannot.
[[nodiscard]] inline bool rj_is_gpu_device_stat(const struct stat &st) {
  return is_real_gpu_device(st, InterposerContext::ctx.host_kfd_rdev());
}

/// @brief Append @p src_len bytes of @p src to @p out, bounded.
/// @returns False if the result would not fit, leaving @p out unusable.
[[nodiscard]] inline bool rj_path_append(char *out, size_t out_size, size_t *len, const char *src,
                                         size_t src_len) {
  if (*len + src_len + 1 > out_size) {
    return false;
  }
  std::memcpy(out + *len, src, src_len);
  *len += src_len;
  out[*len] = '\0';
  return true;
}

/// @brief Resolve an open-like (dirfd, path) pair to an absolute path.
/// @details Fixed buffers and no allocation. A child forked from a multithreaded
/// parent can inherit a held malloc arena lock, so this is as barred from allocating
/// as it is from taking a mutex; that also rules out snprintf's %s machinery, hence
/// the hand-built descriptor path.
/// @returns False when the pair cannot be resolved into @p out_size bytes.
[[nodiscard]] inline bool rj_child_absolute_path(int dirfd, const char *path, char *out,
                                                 size_t out_size) {
  if (out_size == 0) {
    return false;
  }
  out[0] = '\0';
  size_t len = 0;

  if (path[0] != '/') {
    if (dirfd == AT_FDCWD) {
      if (!::getcwd(out, out_size)) {
        return false;
      }
      len = std::strlen(out);
    } else if (dirfd >= 0) {
      char link[sizeof("/proc/self/fd/") + 20];
      static constexpr char kPrefix[] = "/proc/self/fd/";
      size_t n = sizeof(kPrefix) - 1;
      std::memcpy(link, kPrefix, n);
      char digits[20];
      size_t d = 0;
      unsigned v = static_cast<unsigned>(dirfd);
      do {
        digits[d++] = static_cast<char>('0' + v % 10);
        v /= 10;
      } while (v > 0 && d < sizeof(digits));
      while (d > 0) {
        link[n++] = digits[--d];
      }
      link[n] = '\0';

      auto &real = InterposerContext::real();
      if (!real.readlink_fn) {
        return false;
      }
      const ssize_t got = real.readlink_fn(link, out, out_size - 1);
      if (got <= 0) {
        return false;
      }
      out[got] = '\0';
      len = static_cast<size_t>(got);
    } else {
      return false;
    }
    if (!rj_path_append(out, out_size, &len, "/", 1)) {
      return false;
    }
  }
  return rj_path_append(out, out_size, &len, path, std::strlen(path));
}

/// @brief Collapse repeated separators, "." and ".." in place, lexically.
/// @details Lexical is exactly right for the one caller: it runs only when the
/// target does not exist, so there is no final component left for a symlink to
/// redirect. @p p must be absolute.
inline void rj_path_normalize(char *p) {
  p[0] = '/';
  char *out = p + 1;
  const char *in = p + 1;
  while (*in == '/') {
    ++in;
  }
  while (*in) {
    const char *start = in;
    while (*in && *in != '/') {
      ++in;
    }
    const size_t seg = static_cast<size_t>(in - start);
    if (seg == 1 && start[0] == '.') {
      // "." names the directory already written.
    } else if (seg == 2 && start[0] == '.' && start[1] == '.') {
      if (out > p + 1) {
        while (out > p + 1 && out[-1] != '/') {
          --out;
        }
        if (out > p + 1) {
          --out; // and off the separator that preceded it
        }
      }
    } else {
      // The separator goes BEFORE the segment, never after it. Writing a trailing
      // one would land on the NUL the read cursor is about to reach, and the
      // separator skip below would then walk `in` off the end of the string.
      if (out > p + 1) {
        *out++ = '/';
      }
      std::memmove(out, start, seg);
      out += seg;
    }
    while (*in == '/') {
      ++in;
    }
  }
  *out = '\0';
}

/// @brief True if @p p is an endpoint rocJITsu serves from the emulator.
/// @details Mirrors what the PARENT matches on: open() compares "/dev/kfd" exactly
/// and open_synthetic_drm_fd() matches the "/dev/dri/renderD" prefix. Both are
/// spellings, not device identities, so both hold whether or not the host has a
/// matching node. @p p must already be normalized.
[[nodiscard]] inline bool rj_path_names_emulated_endpoint(const char *p) {
  if (std::strcmp(p, "/dev/kfd") == 0) {
    return true;
  }
  static constexpr char kRenderPrefix[] = "/dev/dri/renderD";
  constexpr size_t kRenderPrefixLen = sizeof(kRenderPrefix) - 1;
  if (std::strncmp(p, kRenderPrefix, kRenderPrefixLen) != 0 || p[kRenderPrefixLen] == '\0') {
    return false;
  }
  for (const char *d = p + kRenderPrefixLen; *d; ++d) {
    if (*d < '0' || *d > '9') {
      return false;
    }
  }
  return true;
}

/// @brief True if an open-like call would land on a GPU device node.
/// @details Used ONLY by the forked-child gate, so it must classify without touching
/// any inherited interposer state -- no mutexes, no containers, no driver pointers.
///
/// Identity FIRST: it stat()s the resolved target and compares the device
/// major/minor, so "/dev//kfd", "/dev/./kfd", a symlink, a cwd-relative path and
/// openat(dirfd, "kfd", ...) are all caught, where a string compare catches only the
/// literal form. The stat goes through the pass-through table, never our own hook.
///
/// Spelling SECOND, and only when there is no node to identify. Identity is the
/// stronger test, but it needs something to stat, and a host with no GPU device nodes
/// -- CI, and any pure-emulation deployment -- has nothing to offer it. The parent
/// still serves those endpoints from the emulator there, because it matches on
/// spelling, so the child has to recognize the same spellings or its contract would
/// silently depend on the box having hardware.
///
/// Fails CLOSED: if the target cannot be classified it is treated as a GPU endpoint,
/// because the cost of a false positive (a child gets ENODEV on some unrelated node)
/// is far below the cost of a false negative (a child silently acquires real
/// hardware). Character devices only, so ordinary files are never refused.
[[nodiscard]] inline bool rj_child_open_hits_gpu_device(int dirfd, const char *path) {
  // Not a classification failure: there is no target to classify. open(nullptr) is
  // the caller's own bug and libc answers it with EFAULT, which this path has to
  // reproduce rather than convert into ENODEV.
  if (!path) {
    return false;
  }
  auto &real = InterposerContext::real();
  // Unresolved pass-through table: nothing here can classify anything, so this IS
  // the "cannot be classified" case and fails closed like the rest. Refusing is
  // also the only safe answer available -- the non-refused path forwards through
  // real.openat, which is one of the symbols missing here.
  if (!real.fstat_fn || !real.openat || !real.close) {
    return true;
  }

  // O_PATH resolves symlink chains and relative components against dirfd WITHOUT
  // opening the device, so classification has no side effects on real hardware.
  int probe = real.openat(dirfd, path, O_PATH | O_CLOEXEC, 0);
  if (probe < 0) {
    // No node there to identify -- but the interposer synthesizes GPU endpoints by
    // SPELLING (open() compares "/dev/kfd" exactly; open_synthetic_drm_fd() matches
    // the render-node prefix), so the parent would have served this open from the
    // emulator regardless of what the host has under /dev. Identity classification
    // is inert on such a host: host_kfd_rdev() stays 0 with nothing to record, and
    // there is no node to stat. Falling through would hand the child a plain ENOENT
    // for an endpoint its parent holds open, making the contract depend on whether
    // the box happens to have hardware -- so match the parent's own rule instead.
    char resolved[PATH_MAX];
    // Unresolvable pair (readlink failed, or the joined path exceeds PATH_MAX):
    // the spelling cannot be compared either, so both classifiers have now come up
    // empty and the documented fail-closed rule applies.
    if (!rj_child_absolute_path(dirfd, path, resolved, sizeof(resolved))) {
      return true;
    }
    rj_path_normalize(resolved);
    return rj_path_names_emulated_endpoint(resolved);
  }
  struct stat st {};
  const int rc = real.fstat_fn(probe, &st);
  real.close(probe);
  if (rc != 0) {
    return true; // Unclassifiable: fail closed.
  }
  return rj_is_gpu_device_stat(st);
}

/// @brief True if @p fd currently refers to a real GPU device.
/// @details Lock-free and state-free: one passthrough fstat, no interposer mutex,
/// container or pointer. That is what makes it usable from a forked child, where
/// every inherited lock is suspect.
[[nodiscard]] inline bool rj_fd_is_real_gpu(int fd) {
  if (fd < 0) {
    return false;
  }
  auto &real = InterposerContext::real();
  if (!real.fstat_fn) {
    return false;
  }
  struct stat st {};
  if (real.fstat_fn(fd, &st) != 0) {
    return false;
  }
  return rj_is_gpu_device_stat(st);
}

/// @brief Refuse an operation a forked child aimed at an inherited real GPU fd.
/// @details Hardware-backed GuestKfd holds a real /dev/kfd descriptor, and fork()
/// copies the whole descriptor table, so making the APPLICATION-facing fd synthetic
/// does not stop a child from finding the real one (e.g. by walking /proc/self/fd)
/// and using or laundering it across exec. Child pass-through paths therefore check
/// the descriptor's identity, not just the path used to obtain it.
///
/// This is a COOPERATIVE, API-level contract, not a security boundary: it defends
/// against a child that inherits hardware by accident, which is the realistic
/// failure, but interposition cannot stop a child that issues raw syscalls or
/// receives a descriptor over a unix socket. A hard guarantee requires hardware KFD
/// ownership to live outside the process (daemon mode), which is tracked separately.
[[nodiscard]] inline bool rj_child_refuses_fd(int fd) {
  if (!rj_fd_is_real_gpu(fd)) {
    return false;
  }
  errno = ENODEV;
  return true;
}

/// @brief Pass an open through to libc, then VERIFY what was actually opened.
/// @details Closes the classify-then-reopen window: the O_PATH probe and the real
/// open resolve the path twice, so a target swapped in between could slip a real GPU
/// node past classification. Re-checking the descriptor we actually got makes the
/// decision depend on the object opened rather than on the name resolved earlier. A
/// GPU node that arrives this way is closed immediately, so the child never retains
/// a usable real-hardware descriptor.
[[nodiscard]] inline int rj_child_open_verified(int dirfd, const char *path, int flags,
                                                mode_t mode) {
  auto &real = InterposerContext::real();
  int fd = real.openat(dirfd, path, flags, mode);
  if (fd < 0) {
    return fd;
  }
  struct stat st {};
  if (real.fstat_fn && real.fstat_fn(fd, &st) == 0 && rj_is_gpu_device_stat(st)) {
    real.close(fd);
    errno = ENODEV;
    return -1;
  }
  return fd;
}

/// @brief Handle an open-like call to a GPU endpoint from a forked child.
/// @details Deliberately FAILS instead of passing through to libc. Passing through
/// would open the HOST's real /dev/kfd or render node when one exists, silently
/// moving the child off the emulator and onto real hardware -- a far worse outcome
/// than an error, and one that could corrupt real GPU state. ENODEV matches what the
/// interposer already returns when no backend can serve a request.
[[nodiscard]] inline bool rj_child_must_refuse_open(int dirfd, const char *path, int *out_errno) {
  if (!rj_child_open_hits_gpu_device(dirfd, path)) {
    return false;
  }
  *out_errno = ENODEV;
  return true;
}

/// @brief True when this process owns the interposer state and may touch it.
/// @details False in a process that inherited this address space through fork/vfork
/// after backend initialization and has not yet exec'd. Such a child may hold locks
/// whose owners no longer exist and containers a vanished thread was mid-mutation on. Every
/// interposed entry point must therefore test this BEFORE in_construction, any driver or remote
/// snapshot, fd classification, path redirection, logging that reaches context state,
/// or any mutex -- i.e. before touching anything inherited at all.
///
/// Callers must already have confirmed real().ready(); this deliberately does not
/// re-test it, because the not-ready early path differs per hook (raw syscall or
/// dlsym) and must run first.
[[nodiscard]] inline bool rj_owns_interposer_state() {
  return InterposerContext::ctx.owned_by_current_process();
}

RJ_INTERPOSER_EXPORT int open(const char *path, int flags, ...) {
  if (recursive_mutation()) {
    return -1;
  }
  mode_t mode = 0;
  if (flags & O_CREAT) {
    va_list ap;
    va_start(ap, flags);
    mode = static_cast<mode_t>(va_arg(ap, int));
    va_end(ap);
  }

  assert(InterposerContext::real().ready());
  // ready() first, as openat() and every other entry point does. owner_pid_ is zero
  // until init() runs, so before the constructor rj_owns_interposer_state() is false
  // for the OWNER too -- taking the child branch there would fail closed on an
  // unresolved passthrough table and turn every open() in that window, GPU endpoint
  // or not, into ENODEV.
  if (InterposerContext::real().ready() && !rj_owns_interposer_state()) {
    int refuse_errno = 0;
    if (rj_child_must_refuse_open(AT_FDCWD, path, &refuse_errno)) {
      errno = refuse_errno;
      return -1;
    }
    return rj_child_open_verified(AT_FDCWD, path, flags, mode);
  }
  auto *volatile p = path;
  if (!p || InterposerContext::in_construction) {
    return InterposerContext::real().openat(AT_FDCWD, path, flags, mode);
  }

  if (auto drm_fd = open_synthetic_drm_fd(path); drm_fd.handled) {
    return drm_fd.fd;
  }

  if (std::strcmp(path, "/dev/kfd") == 0) {
    // Honor pending cancellation before taking either backend lock. Once
    // published, the new descriptor must reach the caller.
    pthread_testcancel();
    DeferCancellation guard;
    if (auto fd = InterposerContext::ctx.get_or_create_remote(guard)) {
      return *fd;
    }
    if (require_selected_daemon()) {
      if (errno == 0) {
        errno = ENODEV;
      }
      return -1;
    }

    return InterposerContext::ctx.open_local();
  }

  std::string redirected = InterposerContext::ctx.redirect_sysfs_path(path);
  if (redirected.empty()) {
    redirected = redirect_sys_dev_char(path);
  }
  if (!redirected.empty()) {
    return InterposerContext::ctx.open_file(AT_FDCWD, redirected.c_str(), flags, mode, &redirected);
  }

  return InterposerContext::ctx.open_file(AT_FDCWD, path, flags, mode);
}

RJ_INTERPOSER_EXPORT int creat(const char *path, mode_t mode) {
  if (recursive_mutation()) {
    return -1;
  }
  // libc can detach before waiting for a global flush. Even a new
  // file with the same inode proves that the previous close detached.
  // Keep creat on the native path and the observation signal-safe.
  const int flags = O_WRONLY | O_CREAT | O_TRUNC | O_LARGEFILE;
  const auto &real = InterposerContext::real();
  if (!real.ready()) {
    return static_cast<int>(syscall(SYS_openat, AT_FDCWD, path, flags, mode));
  }
  const auto before = rj_owns_interposer_state() ? rocjitsu::PrivateKfdFd::before_open() : 0;
  if (!rj_owns_interposer_state()) {
    return real.openat(AT_FDCWD, path, flags, mode);
  }
  const int fd =
      rocjitsu::PrivateKfdFd::install([&] { return real.openat(AT_FDCWD, path, flags, mode); });
  if (rj_owns_interposer_state()) {
    rocjitsu::PrivateKfdFd::delivered(fd, before);
  }
  return fd;
}

RJ_INTERPOSER_EXPORT int creat64(const char *path, mode_t mode) { return creat(path, mode); }

RJ_INTERPOSER_EXPORT int open64(const char *path, int flags, ...) {
  mode_t mode = 0;
  if (flags & O_CREAT) {
    va_list ap;
    va_start(ap, flags);
    mode = static_cast<mode_t>(va_arg(ap, int));
    va_end(ap);
  }
  return open(path, flags, mode);
}

RJ_INTERPOSER_EXPORT int __open_2(const char *path, int oflag) { return open(path, oflag, 0); }

RJ_INTERPOSER_EXPORT int __open64_2(const char *path, int oflag) { return open(path, oflag, 0); }

RJ_INTERPOSER_EXPORT int __openat_2(int dirfd, const char *path, int oflag) {
  return openat(dirfd, path, oflag, 0);
}

RJ_INTERPOSER_EXPORT int __openat64_2(int dirfd, const char *path, int oflag) {
  return openat(dirfd, path, oflag, 0);
}

RJ_INTERPOSER_EXPORT int openat(int dirfd, const char *path, int flags, ...) {
  if (recursive_mutation()) {
    return -1;
  }
  mode_t mode = 0;
  if (flags & O_CREAT) {
    va_list ap;
    va_start(ap, flags);
    mode = static_cast<mode_t>(va_arg(ap, int));
    va_end(ap);
  }

  if (InterposerContext::real().ready() && !rj_owns_interposer_state()) {
    int refuse_errno = 0;
    if (rj_child_must_refuse_open(dirfd, path, &refuse_errno)) {
      errno = refuse_errno;
      return -1;
    }
    return rj_child_open_verified(dirfd, path, flags, mode);
  }
  auto *volatile p_at = path;
  if (!p_at) {
    return InterposerContext::real().openat(dirfd, path, flags, mode);
  }
  if (InterposerContext::in_construction) {
    return InterposerContext::real().openat(dirfd, path, flags, mode);
  }

  if (path[0] == '/') {
    if (auto drm_fd = open_synthetic_drm_fd(path); drm_fd.handled) {
      return drm_fd.fd;
    }

    std::string redirected = InterposerContext::ctx.redirect_sysfs_path(path);
    if (redirected.empty()) {
      redirected = redirect_sys_dev_char(path);
    }
    if (!redirected.empty()) {
      return InterposerContext::ctx.open_file(AT_FDCWD, redirected.c_str(), flags, mode,
                                              &redirected);
    }
  } else if (dirfd != AT_FDCWD) {
    auto dir_path = InterposerContext::ctx.lookup_sysfs(dirfd);
    if (!dir_path.empty()) {
      std::string full = dir_path + "/" + path;
      return InterposerContext::ctx.open_file(AT_FDCWD, full.c_str(), flags, mode, &full);
    }
  }

  return InterposerContext::ctx.open_file(dirfd, path, flags, mode);
}

RJ_INTERPOSER_EXPORT int openat64(int dirfd, const char *path, int flags, ...) {
  mode_t mode = 0;
  if (flags & O_CREAT) {
    va_list ap;
    va_start(ap, flags);
    mode = static_cast<mode_t>(va_arg(ap, int));
    va_end(ap);
  }
  return openat(dirfd, path, flags, mode);
}

static int close_owned_fd(int fd, const DeferCancellation &guard, rocjitsu::PrivateKfdFd *pin,
                          DeferredSignals *retiring, bool exiting = false);

RJ_INTERPOSER_EXPORT int close(int fd) {
  if (recursive_mutation()) {
    return -1;
  }
  assert(InterposerContext::real().ready());
  // A vfork child shares the parent's address space until exec/_exit but has a
  // separate descriptor table. Descriptor cleanup in that window must close the
  // child's fd without clearing the parent's KFD/DRM bookkeeping.
  if (!InterposerContext::ctx.owned_by_current_process()) {
    return InterposerContext::real().close(fd);
  }
  pthread_testcancel();
  int result;
  {
    DeferCancellation guard;
    DeferredSignals retiring;
    retiring.block();
    result = close_owned_fd(fd, guard, nullptr, &retiring);
    retiring.restore();
  }
  // close is itself a cancellation point, even if a request arrived
  // while the native close was lingering or waiting for another closer.
  pthread_testcancel();
  return result;
}

static int close_owned_fd(int fd, const DeferCancellation &guard, rocjitsu::PrivateKfdFd *pin,
                          DeferredSignals *retiring, bool exiting) {
  auto &ctx = InterposerContext::ctx;
  InterposerContext::StreamRelease recipient;
  auto &displaced = recipient.displaced;
  int result = 0;
  int host_error = 0;
  bool ordinary = false;
  {
    // Destroy the snapshot after unlocking, and before any backend release
    // which may wait for the last snapshot to complete VM destruction.
    std::shared_ptr<LinuxKfd> driver;
    auto lifecycle = ctx.lock_fd_lifecycle();
    // Only an unrelated close must refuse a busy slot. Our mapping
    // can borrow the source of a returned but still unpublished dup.
    // Wait with cancellation masked until its route can be retired.
    std::optional<rocjitsu::PrivateKfdFd::Mode> mode;
    for (;;) {
      if (!ctx.wait_for_fds(lifecycle, fd, -1, pin ? nullptr : &guard, retiring, &mode)) {
        errno = EBUSY;
        return -1;
      }
      if (!pin) {
        break;
      }
      bool retry = false;
      rocjitsu::PrivateKfdFd::change_private_pin(*retiring, [&] { return pin->release(); }, retry);
      if (!retry) {
        break;
      }
      // The pin is still indexed as busy. Release lifecycle before
      // handling a signal, then recheck the slot and its reservations.
      lifecycle.unlock();
      retiring->restore();
      retiring->block();
      lifecycle.lock();
    }
    // A native close can leave application tracking on a now-private
    // slot. Retire the tracking, but never close the new owner's file.
    const bool absent = rocjitsu::descriptor_absent(fd);
    const bool owned = !absent && !pin && (mode || InterposerContext::PrivateDrmFd::owns(fd));
    ordinary = !absent && !owned && !ctx.has_live_route(fd, true);
    const bool routed = !absent && !owned && !ordinary;
    if (!routed) {
      displaced = ctx.publish_route(fd, {}, false);
    }
    if (absent) {
      result = -1;
      host_error = EBADF;
    } else if (!owned) {
      if (ordinary) {
        driver = ctx.driver();
      }
      if (!driver || (fd != driver->fd() && !driver->owns_fd(fd))) {
        if (routed) {
          recipient.serial = ctx.publication(fd);
          ctx.start_stream_release(fd, recipient.serial, recipient);
        }
        auto abandon = [&] {
          DeferCancellation release;
          retiring->block();
          ctx.retire_references(
              *retiring, release, [&] { return ctx.reconcile_dup_target(std::move(displaced)); },
              true);
        };
        rocjitsu::with_exit_cleanup(abandon, [&] {
          result = ctx.close_unlocked(fd, lifecycle, ordinary && !pin ? &guard : nullptr,
                                      std::move(driver), pin ? nullptr : retiring,
                                      routed ? &recipient : nullptr);
        });
        host_error = errno;
      }
    }
  }
  // NOTE: a GEM/dmabuf mapping is NOT torn down when a transient dmabuf EXPORT fd
  // closes. ROCr closes that fd immediately after VMemorySetAccessPerHandle()
  // returns, while the GPU mapping must stay live for the caller. GEM state is keyed
  // by a stable GEM handle and released on DRM_IOCTL_GEM_CLOSE (see the ioctl
  // handler). Closing the DRM FILE itself, however, is the true backstop: reap any
  // handles still open on it (mirroring the kernel dropping a drm_file's GEM
  // objects) so a leaked/never-GEM_CLOSE'd handle cannot outlive its DRM file.
  const int rc = ctx.retire_references(
      *retiring, guard, [&] { return ctx.reconcile_dup_target(std::move(displaced)); }, exiting);
  if (!ordinary && rc < 0) {
    errno = -rc;
    return -1;
  }
  if (result < 0) {
    errno = host_error;
  }
  return result;
}

// Runs at library finalization. As an LD_PRELOAD lib we may finalize before HIP
// and ROCR, which can still hold KFD descriptors and issue an implicit
// hsa_shut_down() from THEIR finalizers. So only RECORD the shutdown request here;
// the VM is destroyed later, when the final KFD client closes and the simulator is
// idle (via release_local_open()). Destroying it now would make HIP's later scratch
// release hang against a gone driver.
//
// This deferred, reference-counted teardown is what makes cross-library ordering
// safe — NOT the destructor priority. GCC destructor priorities only order
// .fini_array entries WITHIN this DSO; the KFD-closing finalizers that matter live
// in other DSOs (HIP/ROCR) and are ordered relative to librocjitsu.so by dynamic
// finalization order (an LD_PRELOAD lib finalizes before its dependents), which no
// attribute here can change. Since this finalizer is now idempotent and only
// records a request, its priority is immaterial; default priority is used simply
// because the old destructor(101) special-casing is no longer needed.
__attribute__((destructor)) void rj_interposer_shutdown() {
  // PID gate FIRST, before anything else. A forked child that calls exit() instead
  // of exec() runs this finalizer too, and request_local_vm_shutdown() takes
  // init_mutex_ -- inherited, possibly locked by a parent thread that does not exist
  // here. The parent owns this VM's teardown; a child must never attempt it.
  if (!InterposerContext::ctx.owned_by_current_process()) {
    return;
  }
  InterposerContext::ctx.request_local_vm_shutdown();
}

// Use the public symbol without inheriting libc's noexcept declaration: a signal
// handler may terminate a thread blocked in a simulated ioctl via pthread_exit.
RJ_INTERPOSER_EXPORT int rj_ioctl(int fd, unsigned long request, ...) asm("ioctl");
RJ_INTERPOSER_EXPORT int rj_ioctl(int fd, unsigned long request, ...) {
  if (recursive_mutation()) {
    return -1;
  }
  assert(InterposerContext::real().ready());
  va_list ap;
  va_start(ap, request);
  void *arg = va_arg(ap, void *);
  va_end(ap);
  if (!rj_owns_interposer_state()) {
    if (rj_child_refuses_fd(fd)) {
      return -1;
    }
    return InterposerContext::real().ioctl(fd, request, arg);
  }

  if (request == SYNC_IOC_MERGE && arg) {
    if (auto result =
            InterposerContext::ctx.merge_sync_files(fd, static_cast<sync_merge_data *>(arg))) {
      return kfd_ioctl_ret(*result);
    }
    return InterposerContext::real().ioctl(fd, request, arg);
  }

  constexpr unsigned kDrmIoctlType = 'd';
  constexpr unsigned kDrmIoctlNrVersion = 0x00;
  constexpr unsigned kDrmIoctlNrGemClose = _IOC_NR(DRM_IOCTL_GEM_CLOSE);
  constexpr unsigned kDrmIoctlNrAmdgpuInfo = DRM_COMMAND_BASE + DRM_AMDGPU_INFO;
  constexpr unsigned kDrmIoctlNrGemVa = DRM_COMMAND_BASE + DRM_AMDGPU_GEM_VA;
  constexpr unsigned kDrmIoctlNrPrimeFdToHandle = _IOC_NR(DRM_IOCTL_PRIME_FD_TO_HANDLE);
  constexpr unsigned kDrmIoctlNrPrimeHandleToFd = _IOC_NR(DRM_IOCTL_PRIME_HANDLE_TO_FD);
  constexpr unsigned kDrmIoctlNrSyncobjCreate = _IOC_NR(DRM_IOCTL_SYNCOBJ_CREATE);
  constexpr unsigned kDrmIoctlNrSyncobjDestroy = _IOC_NR(DRM_IOCTL_SYNCOBJ_DESTROY);
  constexpr unsigned kDrmIoctlNrSyncobjTimelineWait = _IOC_NR(DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT);

  // Native backing operations can be cancellation points even though
  // ioctl is not. Keep the mask until after the file reservation drops.
  std::optional<DeferCancellation> transaction;
  auto route_lock = InterposerContext::ctx.lock_fd_lifecycle();
  if (!InterposerContext::ctx.wait_for_route(route_lock, fd)) {
    return kfd_ioctl_ret(-EBUSY);
  }
  auto drm_file_reservation = InterposerContext::ctx.reserve_drm_file_for_ioctl(fd);
  const auto &drm_file = drm_file_reservation.file();
  auto route = drm_file ? InterposerContext::KfdRoute{} : InterposerContext::ctx.lookup_kfd(fd);
  route_lock.unlock();
  if (route.error) {
    errno = route.error;
    return -1;
  }
  auto wait_input = [&](std::unique_lock<std::mutex> &lock, int input) {
    // The ioctl already owns a file or VM. Release it after the
    // inner wait's cleanup drops the lifecycle lock on pthread_exit.
    auto release = [&] {
      route.local.reset();
      route.remote.reset();
      drm_file_reservation.reset();
    };
    bool ready;
    pthread_cleanup_push(+[](void *arg) { (*static_cast<decltype(release) *>(arg))(); }, &release);
    ready = InterposerContext::ctx.wait_for_route(lock, input);
    pthread_cleanup_pop(0);
    return ready;
  };
  if (drm_file) {
    unsigned nr = _IOC_NR(request);
    unsigned type = _IOC_TYPE(request);
    if (type == kDrmIoctlType &&
        (nr == kDrmIoctlNrPrimeFdToHandle || nr == kDrmIoctlNrPrimeHandleToFd ||
         nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD) ||
         nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE) ||
         nr == DRM_COMMAND_BASE + DRM_AMDGPU_GEM_CREATE)) {
      transaction.emplace();
    }
    if (type == kDrmIoctlType && nr == DRM_COMMAND_BASE + DRM_AMDGPU_CS && arg) {
      return kfd_ioctl_ret(
          InterposerContext::ctx.submit_drm_cs(drm_file, static_cast<drm_amdgpu_cs *>(arg)));
    }
    if (type == kDrmIoctlType && nr == DRM_COMMAND_BASE + DRM_AMDGPU_WAIT_CS && arg) {
      return kfd_ioctl_ret(
          InterposerContext::ctx.wait_drm_cs(drm_file, static_cast<drm_amdgpu_wait_cs *>(arg)));
    }
    if (type == kDrmIoctlType && nr == _IOC_NR(DRM_IOCTL_GET_CAP) && arg) {
      auto *cap = static_cast<drm_get_cap *>(arg);
      cap->value = 0;
      if (cap->capability == DRM_CAP_SYNCOBJ || cap->capability == DRM_CAP_SYNCOBJ_TIMELINE) {
        cap->value = 1;
      } else if (cap->capability == DRM_CAP_PRIME) {
        cap->value = DRM_PRIME_CAP_IMPORT;
      }
      return 0;
    }
    if (type == kDrmIoctlType && nr == DRM_COMMAND_BASE + DRM_AMDGPU_CTX && arg) {
      return kfd_ioctl_ret(
          InterposerContext::ctx.drm_context(drm_file, static_cast<drm_amdgpu_ctx *>(arg)));
    }
    if (type == kDrmIoctlType && nr == DRM_COMMAND_BASE + DRM_AMDGPU_VM && arg) {
      return kfd_ioctl_ret(
          InterposerContext::ctx.drm_vm(drm_file, static_cast<drm_amdgpu_vm *>(arg)->in.op));
    }
    if (type == kDrmIoctlType && nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_WAIT) && arg) {
      auto *wait = static_cast<drm_syncobj_wait *>(arg);
      constexpr uint32_t kSupportedFlags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL |
                                           DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT |
                                           DRM_SYNCOBJ_WAIT_FLAGS_WAIT_DEADLINE;
      if ((wait->flags & ~kSupportedFlags) != 0) {
        return kfd_ioctl_ret(-EINVAL);
      }
      drm_syncobj_timeline_wait timeline{};
      timeline.handles = wait->handles;
      timeline.count_handles = wait->count_handles;
      timeline.timeout_nsec = wait->timeout_nsec;
      timeline.flags = wait->flags;
      int result = InterposerContext::ctx.wait_syncobj_timeline(drm_file_reservation, &timeline,
                                                                /*binary=*/true);
      wait->first_signaled = timeline.first_signaled;
      return kfd_ioctl_ret(result);
    }
    if (type == kDrmIoctlType &&
        (nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_SIGNAL) || nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_RESET)) &&
        arg) {
      auto *array = static_cast<drm_syncobj_array *>(arg);
      if (array->pad) {
        return kfd_ioctl_ret(-EINVAL);
      }
      return kfd_ioctl_ret(
          InterposerContext::ctx.update_syncobjs(drm_file, array->handles, 0, array->count_handles,
                                                 nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_RESET)));
    }
    if (type == kDrmIoctlType && nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL) && arg) {
      auto *array = static_cast<drm_syncobj_timeline_array *>(arg);
      if (array->flags) {
        return kfd_ioctl_ret(-EINVAL);
      }
      return kfd_ioctl_ret(InterposerContext::ctx.update_syncobjs(
          drm_file, array->handles, array->points, array->count_handles, false));
    }
    if (type == kDrmIoctlType && nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD) && arg) {
      return kfd_ioctl_ret(
          InterposerContext::ctx.export_syncobj(drm_file, *static_cast<drm_syncobj_handle *>(arg)));
    }
    if (type == kDrmIoctlType && nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE) && arg) {
      auto lifecycle = InterposerContext::ctx.lock_fd_lifecycle();
      if (!wait_input(lifecycle, static_cast<drm_syncobj_handle *>(arg)->fd)) {
        return kfd_ioctl_ret(-EBUSY);
      }
      return kfd_ioctl_ret(
          InterposerContext::ctx.import_syncobj(drm_file, *static_cast<drm_syncobj_handle *>(arg)));
    }
    if (type == kDrmIoctlType && nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_QUERY) && arg) {
      return kfd_ioctl_ret(InterposerContext::ctx.query_syncobjs(
          drm_file, *static_cast<drm_syncobj_timeline_array *>(arg)));
    }
    if (type == kDrmIoctlType && nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_TRANSFER) && arg) {
      return kfd_ioctl_ret(InterposerContext::ctx.transfer_syncobj(
          drm_file, *static_cast<drm_syncobj_transfer *>(arg)));
    }
    if (type == kDrmIoctlType && nr == kDrmIoctlNrVersion && arg) {
      // Simulated GEM provides the zero-filled VRAM guaranteed by DRM 3.59.
      constexpr int kSimulatedDrmVersionMajor = 3;
      constexpr int kSimulatedDrmVersionMinor = 59;
      constexpr int kSimulatedDrmVersionPatchlevel = 0;
      auto *ver = static_cast<drm_version *>(arg);
      ver->version_major = kSimulatedDrmVersionMajor;
      ver->version_minor = kSimulatedDrmVersionMinor;
      ver->version_patchlevel = kSimulatedDrmVersionPatchlevel;
      static constexpr const char drv_name[] = "amdgpu";
      constexpr size_t kNameStrLen = sizeof(drv_name) - 1;
      // Mirror the kernel's drm_version contract: copy at most the caller's
      // advertised buffer length, and only write the NUL terminator when the
      // buffer has room for it. A caller that sized name to exactly the queried
      // length must not get a terminator written one byte past the end.
      if (ver->name && ver->name_len > 0) {
        size_t copy = ver->name_len < kNameStrLen ? ver->name_len : kNameStrLen;
        std::memcpy(ver->name, drv_name, copy);
        if (ver->name_len > kNameStrLen) {
          ver->name[kNameStrLen] = '\0';
        }
      }
      ver->name_len = kNameStrLen;
      if (ver->date && ver->date_len > 0) {
        ver->date[0] = '\0';
      }
      ver->date_len = 1;
      if (ver->desc && ver->desc_len > 0) {
        ver->desc[0] = '\0';
      }
      ver->desc_len = 1;
      return 0;
    }
    if (type == kDrmIoctlType && nr == kDrmIoctlNrPrimeHandleToFd && arg) {
      auto *prime = static_cast<drm_prime_handle *>(arg);
      int exported = InterposerContext::ctx.prime_export(drm_file, prime->handle, prime->flags);
      if (exported < 0) {
        return kfd_ioctl_ret(exported);
      }
      prime->fd = exported;
      return 0;
    }
    if (type == kDrmIoctlType && nr == kDrmIoctlNrPrimeFdToHandle && arg) {
      auto *prime = static_cast<drm_prime_handle *>(arg);
      if (prime->fd < 0) {
        errno = EINVAL;
        return -1;
      }
      auto lifecycle = InterposerContext::ctx.lock_fd_lifecycle();
      if (!wait_input(lifecycle, prime->fd)) {
        return kfd_ioctl_ret(-EBUSY);
      }
      // The backing adapter recognizes native files and opaque tokens as regular
      // storage. Reject other sockets, pipes, device nodes, and descriptors the
      // interposer serves itself so fd reuse cannot misclassify them as exports.
      struct stat kind {};
      if (InterposerContext::ctx.is_interposer_fd(prime->fd) ||
          rocjitsu::stat_memory_backing(prime->fd, &kind) != 0 || !S_ISREG(kind.st_mode)) {
        errno = EINVAL;
        return -1;
      }

      rocjitsu::PrivateKfdFd::Replacement capture;
      if (!InterposerContext::PrivateDrmFd::reserve_dup(prime->fd, -1, capture)) {
        return -1;
      }
      prime->handle = InterposerContext::ctx.prime_import(prime->fd, drm_file);
      InterposerContext::ctx.finish_replacement(capture);
      if (prime->handle == 0) {
        errno = EBADF;
        return -1;
      }
      return 0;
    }
    if (type == kDrmIoctlType && nr == DRM_COMMAND_BASE + DRM_AMDGPU_GEM_CREATE && arg) {
      auto *create = static_cast<drm_amdgpu_gem_create *>(arg);
      const auto request = create->in;
      return kfd_ioctl_ret(
          InterposerContext::ctx.create_gem(drm_file, request, &create->out.handle));
    }
    if (type == kDrmIoctlType && nr == DRM_COMMAND_BASE + DRM_AMDGPU_GEM_MMAP && arg) {
      auto *map = static_cast<drm_amdgpu_gem_mmap *>(arg);
      const uint32_t handle = map->in.handle;
      uint64_t offset = 0;
      int result = InterposerContext::ctx.gem_mmap_offset(drm_file, handle, &offset);
      if (result != 0) {
        return kfd_ioctl_ret(result);
      }
      map->out.addr_ptr = offset;
      return 0;
    }
    if (type == kDrmIoctlType && nr == DRM_COMMAND_BASE + DRM_AMDGPU_GEM_METADATA && arg) {
      if (_IOC_SIZE(request) < sizeof(drm_amdgpu_gem_metadata)) {
        errno = EINVAL;
        return -1;
      }
      return kfd_ioctl_ret(InterposerContext::ctx.gem_metadata(
          drm_file, static_cast<drm_amdgpu_gem_metadata *>(arg)));
    }
    if (type == kDrmIoctlType && nr == DRM_COMMAND_BASE + DRM_AMDGPU_GEM_OP && arg) {
      if (_IOC_SIZE(request) < sizeof(drm_amdgpu_gem_op)) {
        errno = EINVAL;
        return -1;
      }
      return kfd_ioctl_ret(
          InterposerContext::ctx.gem_op(drm_file, static_cast<drm_amdgpu_gem_op *>(arg)));
    }
    if (type == kDrmIoctlType && nr == kDrmIoctlNrSyncobjCreate && arg) {
      auto *create = static_cast<drm_syncobj_create *>(arg);
      return kfd_ioctl_ret(
          InterposerContext::ctx.create_syncobj(drm_file, create->flags, &create->handle));
    }
    if (type == kDrmIoctlType && nr == kDrmIoctlNrSyncobjDestroy && arg) {
      auto *destroy = static_cast<drm_syncobj_destroy *>(arg);
      if (destroy->pad != 0) {
        errno = EINVAL;
        return -1;
      }
      return kfd_ioctl_ret(InterposerContext::ctx.destroy_syncobj(drm_file, destroy->handle));
    }
    if (type == kDrmIoctlType && nr == kDrmIoctlNrSyncobjTimelineWait && arg) {
      return kfd_ioctl_ret(InterposerContext::ctx.wait_syncobj_timeline(
          drm_file_reservation, static_cast<drm_syncobj_timeline_wait *>(arg)));
    }
    if (type == kDrmIoctlType && nr == kDrmIoctlNrAmdgpuInfo && arg) {
      // Service the AMDGPU_INFO queries that real libdrm_amdgpu issues during
      // amdgpu_device_initialize / amdgpu_query_gpu_info_init. Answering these
      // at the ioctl layer lets real libdrm run unmodified (no library shim).
      // The init cascade (amdgpu_gpu_info.c) requires, in order:
      //   ACCEL_WORKING (must be nonzero or init aborts), DEV_INFO,
      //   READ_MMR_REG (gb_addr_cfg is mandatory for all families),
      //   VRAM_GTT, MEMORY. Failures (-1) abort device init.
      auto *info = static_cast<drm_amdgpu_info *>(arg);
      // Answer from the FILE's own backend rather than re-deriving one from the
      // published pointer. The file's lease already names the backend that owns this
      // render node, so this cannot consult a driver that does not.
      auto gpu_info = interposer_gpu_info_for(drm_file);
      if (!gpu_info) {
        errno = ENODEV;
        return -1;
      }
      const Sysfs::GpuInfo *gpu = &*gpu_info;
      auto *out = info->return_pointer ? reinterpret_cast<void *>(info->return_pointer) : nullptr;
      if (!out || info->return_size == 0) {
        return 0;
      }
      std::memset(out, 0, info->return_size);
      const uint32_t major = gpu->gfx_target_version / 10000;
      const bool rdna1 = gpu->gfx_target_version >= 100100 && gpu->gfx_target_version <= 100102;
      const bool rdna_compute = rdna1 || gpu->gfx_target_version == 100300 || major == 11 ||
                                gpu->gfx_target_version / 100 == 1200;

      switch (info->query) {
      case AMDGPU_INFO_TIMESTAMP: {
        const uint64_t timestamp = rocjitsu::amdgpu::gpu_clock_from_ns(
            rocjitsu::amdgpu::hsa_system_timestamp(), gpu->clock_frequency_mhz());
        std::memcpy(out, &timestamp, std::min<size_t>(info->return_size, sizeof(timestamp)));
        return 0;
      }
      case AMDGPU_INFO_HW_IP_INFO: {
        drm_amdgpu_info_hw_ip ip{};
        if (info->query_hw_ip.ip_instance != 0) {
          errno = EINVAL;
          return -1;
        }
        if (rdna_compute && info->query_hw_ip.type <= AMDGPU_HW_IP_COMPUTE) {
          ip.hw_ip_version_major = major;
          ip.hw_ip_version_minor = (gpu->gfx_target_version / 100) % 100;
          ip.ip_discovery_version =
              rocjitsu::kmd::gc_ip_version_for_gfx_target_version(gpu->gfx_target_version) >> 8;
          ip.ib_start_alignment = 32;
          ip.ib_size_alignment = 32;
          ip.available_rings = info->query_hw_ip.type == AMDGPU_HW_IP_COMPUTE ? 0xf : 1;
        }
        std::memcpy(out, &ip, std::min<size_t>(info->return_size, sizeof(ip)));
        return 0;
      }
      case AMDGPU_INFO_HW_IP_COUNT: {
        const uint32_t count =
            rdna_compute && info->query_hw_ip.type <= AMDGPU_HW_IP_COMPUTE ? 1 : 0;
        std::memcpy(out, &count, std::min<size_t>(info->return_size, sizeof(count)));
        return 0;
      }
      case AMDGPU_INFO_MAX_IBS: {
        if (info->return_size >= (AMDGPU_HW_IP_COMPUTE + 1) * sizeof(uint32_t)) {
          static_cast<uint32_t *>(out)[AMDGPU_HW_IP_COMPUTE] = 125;
        }
        if (info->return_size >= sizeof(uint32_t)) {
          static_cast<uint32_t *>(out)[AMDGPU_HW_IP_GFX] = 192;
        }
        return 0;
      }
      case AMDGPU_INFO_ACCEL_WORKING: {
        if (info->return_size >= sizeof(uint32_t)) {
          *static_cast<uint32_t *>(out) = 1u;
        }
        return 0;
      }
      case AMDGPU_INFO_READ_MMR_REG: {
        // libdrm uses GB_ADDR_CONFIG for address-library initialization;
        // other raster/tiling registers remain unmodeled.
        if (info->read_mmr_reg.dword_offset == 0x263e && info->read_mmr_reg.count == 1 &&
            info->return_size >= sizeof(uint32_t)) {
          *static_cast<uint32_t *>(out) =
              rocjitsu::kmd::gb_addr_config_for_gfx_target_version(gpu->gfx_target_version);
        }
        return 0;
      }
      case AMDGPU_INFO_VRAM_GTT: {
        if (info->return_size >= sizeof(drm_amdgpu_info_vram_gtt)) {
          auto *vg = static_cast<drm_amdgpu_info_vram_gtt *>(out);
          vg->vram_size = gpu->local_mem_size;
          vg->vram_cpu_accessible_size = gpu->visible_vram_size;
          vg->gtt_size = gpu->local_mem_size;
        }
        return 0;
      }
      case AMDGPU_INFO_MEMORY: {
        if (info->return_size >= sizeof(drm_amdgpu_memory_info)) {
          auto *m = static_cast<drm_amdgpu_memory_info *>(out);
          m->vram.total_heap_size = gpu->local_mem_size;
          m->vram.usable_heap_size = gpu->local_mem_size;
          m->vram.heap_usage = 0;
          m->vram.max_allocation = gpu->local_mem_size;
          m->cpu_accessible_vram = m->vram;
          m->cpu_accessible_vram.total_heap_size = gpu->visible_vram_size;
          m->cpu_accessible_vram.usable_heap_size = gpu->visible_vram_size;
          m->cpu_accessible_vram.max_allocation = gpu->visible_vram_size;
          m->gtt = m->vram;
        }
        return 0;
      }
      case AMDGPU_INFO_DEV_INFO: {
        drm_amdgpu_info_device dev{};
        dev.device_id = gpu->device_id;
        dev.chip_rev = gpu->revision_id;
        dev.external_rev = rocjitsu::kmd::external_rev_id_for_gfx_target_version(
            gpu->gfx_target_version, gpu->revision_id);
        dev.pci_rev = gpu->pci_revision_id;
        dev.family = gpu->family_id;
        // libdrm reports shader engines, which GpuInfo already stores directly;
        // round-trip the derived KFD array_count to keep the two views pinned to
        // one definition.
        dev.num_shader_engines = rocjitsu::kmd::drm_shader_engine_count(
            gpu->array_count_per_xcc(), gpu->num_shader_arrays_per_engine);
        dev.num_shader_arrays_per_engine = gpu->num_shader_arrays_per_engine;
        dev.gpu_counter_freq = 1000u * gpu->clock_frequency_mhz(); // kHz
        // KFD topology clocks are MHz; the DRM ABI reports kHz.
        dev.max_engine_clock = uint64_t{gpu->max_engine_clk_fcompute} * 1000;
        dev.max_memory_clock = uint64_t{gpu->mem_clk_max} * 1000;
        dev.wave_front_size = gpu->wave_front_size;
        dev.num_cu_per_sh = gpu->num_cu_per_sh;
        dev.num_hw_gfx_contexts =
            rocjitsu::kmd::num_hw_gfx_contexts_for_gfx_target_version(gpu->gfx_target_version);
        dev.vram_type = gpu->vram_type;
        dev.vram_bit_width = gpu->mem_width;
        dev.cu_active_number =
            rocjitsu::kmd::drm_cu_active_number(gpu->simd_count, gpu->simd_per_cu);
        if (rdna_compute) {
          for (uint32_t se = 0; se < std::min(dev.num_shader_engines, 8u); ++se) {
            // The capture supplies an active count. Assign dense logical CU IDs
            // within each SE for drivers that count the bits in this mask.
            uint32_t active = dev.cu_active_number / dev.num_shader_engines +
                              (se < dev.cu_active_number % dev.num_shader_engines);
            for (uint32_t sa = 0; sa < std::min(dev.num_shader_arrays_per_engine, 2u); ++sa) {
              const uint32_t count = std::min({active, dev.num_cu_per_sh, 32u});
              dev.cu_bitmap[se % 4][sa + (se / 4) * 2] = util::mask<uint32_t>(count);
              active -= count;
            }
          }
          dev.num_shader_visible_vgprs = major == 10 ? 1024 : 1536;
          // Navi12 uses HBM2. Its bus width does not follow the GDDR channel
          // mapping, so count the 256 KiB TCC slices in its configured L2.
          dev.num_tcc_blocks = gpu->gfx_target_version == 100101
                                   ? gpu->l2_size_kb / 256
                                   : gpu->mem_width / (major <= 11 ? 16 : 8);
          // Cache sizes in this ioctl are KiB, except MALL which is bytes.
          // RADV uses them to size mandatory graphics-queue preamble buffers.
          dev.tcp_cache_size = major == 10 ? 16 : 32;
          dev.sqc_data_cache_size = 16;
          dev.sqc_inst_cache_size = 32;
          dev.gl1c_cache_size = major == 10 ? 128 : 256;
          dev.gl2c_cache_size = dev.num_tcc_blocks * 256;
          const uint32_t mall_mb_per_tcc =
              major == 10 ? (gpu->gfx_target_version == 100300 ? 8 : 0) : (major == 11 ? 4 : 2);
          dev.mall_size = uint64_t{dev.num_tcc_blocks} * mall_mb_per_tcc * 1024 * 1024;
          dev.num_rb_pipes = dev.num_shader_engines * (rdna1 ? 8 : 4);
          dev.enabled_rb_pipes_mask = util::mask<uint32_t>(std::min(dev.num_rb_pipes, 32u));
          dev.gc_double_offchip_lds_buf = 64;
        }
        // VA aperture — libdrm's VA manager (amdgpu_vamgr_init) needs a sane
        // range. Mirror the KFD GPUVM aperture used elsewhere.
        dev.virtual_address_offset = 0x200000;       // 2 MiB
        dev.virtual_address_max = 0x800000000000ULL; // 47-bit canonical
        dev.virtual_address_alignment = 0x1000;      // 4 KiB
        dev.pte_fragment_size = 0x200000;            // 2 MiB
        dev.gart_page_size = 0x1000;                 // 4 KiB
        dev.high_va_offset = 0xffff800000000000ULL;
        dev.high_va_max = 0xffffffffffffffffULL;

        // Older libdrm headers use a shorter trailing struct. The kernel ABI
        // returns the prefix that fits instead of withholding every field.
        std::memcpy(out, &dev, std::min<size_t>(info->return_size, sizeof(dev)));
        return 0;
      }
      default:
        // Unhandled query: succeed with zero-filled buffer. libdrm tolerates
        // zeros for the optional queries (FW_VERSION, sensors, etc.).
        return 0;
      }
    }
    if (type == kDrmIoctlType && nr == kDrmIoctlNrGemClose && arg) {
      // GEM_CLOSE releases a GEM handle — the true end of the imported BO's
      // lifetime (the transient dmabuf export fd was closed long ago). untrack_gem
      // removes the GPU page-table ranges (through the driver that installed them)
      // BEFORE munmapping the host pages, entirely under fd_mutex_ so no state
      // escapes the lock.
      auto *gc = static_cast<drm_gem_close *>(arg);
      return kfd_ioctl_ret(InterposerContext::ctx.untrack_gem(drm_file, gc->handle));
    }
    if (type == kDrmIoctlType && nr == kDrmIoctlNrGemVa && arg) {
      // GEM_VA updates resident mappings or handle-less sparse VA reservations.
      // Resident mappings lazily mmap the imported BO and update GPU PTEs; sparse
      // reservations only record intervals in the calling DRM-file namespace.
      drm_amdgpu_gem_va request_va{};
      std::memcpy(&request_va, arg, std::min<size_t>(_IOC_SIZE(request), sizeof(request_va)));
      auto *va = &request_va;
      // The kernel waits synchronously for every input fence before touching the
      // VM. This model has no input-fence lookup/wait implementation, so reject a
      // nonzero authoritative count instead of applying the update before its
      // dependencies. The pointer is unused and ignored when the count is zero.
      if (va->num_syncobj_handles != 0) {
        errno = EINVAL;
        return -1;
      }
      // Route through the backend leased by this DRM file, never a separately
      // published local simulator whose GPU page table belongs to another file.
      if (!InterposerContext::ctx.drm_file_is_simulated(drm_file) &&
          !InterposerContext::ctx.drm_file_is_remote(drm_file)) {
        errno = ENODEV;
        return -1;
      }
      const bool publish_timeline = (va->flags & AMDGPU_VM_DELAY_UPDATE) == 0;
      const bool prt = (va->flags & AMDGPU_VM_PAGE_PRT) != 0;
      if (prt && (va->flags & ~(AMDGPU_VM_PAGE_PRT | AMDGPU_VM_DELAY_UPDATE))) {
        return kfd_ioctl_ret(-EINVAL);
      }
      int result = 0;
      switch (va->operation) {
      case AMDGPU_VA_OP_MAP:
      case AMDGPU_VA_OP_REPLACE:
        // REPLACE evicts any prior occupant of the VA range in this DRM-file
        // namespace before installing the new mapping, so closing the old handle
        // cannot later unmap the replacement. MAP rejects a range already in use.
        result = InterposerContext::ctx.gem_map(
            drm_file, va->handle, va->va_address, va->offset_in_bo, va->map_size,
            /*replace=*/va->operation == AMDGPU_VA_OP_REPLACE, publish_timeline,
            va->vm_timeline_syncobj_out, va->vm_timeline_point, prt);
        break;
      case AMDGPU_VA_OP_UNMAP:
        // UNMAP requires the supplied handle to own the exact range.
        result = InterposerContext::ctx.gem_unmap(
            drm_file, va->handle, va->va_address, va->map_size, publish_timeline,
            va->vm_timeline_syncobj_out, va->vm_timeline_point, prt);
        break;
      case AMDGPU_VA_OP_CLEAR:
        // CLEAR is handle-agnostic within the calling DRM-file namespace.
        result = InterposerContext::ctx.gem_clear(drm_file, va->va_address, va->map_size,
                                                  publish_timeline, va->vm_timeline_syncobj_out,
                                                  va->vm_timeline_point);
        break;
      default:
        // Unknown GEM_VA operation — do not claim it succeeded.
        errno = EINVAL;
        return -1;
      }
      if (result != 0) {
        return kfd_ioctl_ret(result);
      }
      return 0;
    }
    // The AMDGPU command range starts at DRM_COMMAND_BASE, while generic DRM
    // requests occupy ranges on both sides of it (timeline syncobj requests, for
    // example, start at 0xbf). Only label requests in the range defined by this
    // shared AMDGPU UAPI as driver-relative commands.
    if (nr >= DRM_COMMAND_BASE && nr < DRM_COMMAND_END) {
      util::Logger::warn("DRM ioctl rejected: nr=0x", std::hex, nr, " (AMDGPU cmd 0x",
                         nr - DRM_COMMAND_BASE, std::dec, ") fd=", fd);
    } else {
      util::Logger::warn("DRM ioctl rejected: nr=0x", std::hex, nr, std::dec,
                         " (core DRM) fd=", fd);
    }
    errno = EINVAL;
    return -1;
  }

  // Pin public inputs before the backend opens files or waits for the
  // RPC lock. Never put the private number into application memory.
  const auto dispatch_input = [&](auto *user) {
    transaction.emplace();
    auto args = *user;
    auto &input = [&]() -> uint32_t & {
      if constexpr (requires { args.dmabuf_fd; }) {
        return args.dmabuf_fd;
      } else {
        return args.enable.dbg_fd;
      }
    }();
    const auto original = input;
    rocjitsu::PrivateKfdFd owned(rocjitsu::PrivateKfdFd::Mode::Busy);
    {
      auto &ctx = InterposerContext::ctx;
      auto lifecycle = ctx.lock_fd_lifecycle();
      if (!wait_input(lifecycle, original)) {
        return kfd_ioctl_ret(-EBUSY);
      }
      rocjitsu::PrivateKfdFd::Replacement capture;
      if (!InterposerContext::PrivateDrmFd::reserve_dup(original, -1, capture)) {
        return -1;
      }
      const int pin = owned.pin(original);
      const int error = errno;
      ctx.finish_replacement(capture);
      if (pin < 0) {
        return kfd_ioctl_ret(-error);
      }
      input = pin;
    }
    // The peer can withhold its reply indefinitely. Cancellation
    // must release both the file and the backend snapshot.
    const int result =
        route.remote
            ? transaction->allow(
                  [&] { return route.remote->ioctl(request, &args, snapshot_local_driver); },
                  [&] {
                    owned = {};
                    route.remote.reset();
                  })
            : route.local->ioctl(request, &args);
    input = original;
    *user = args;
    return kfd_ioctl_ret(result);
  };
  if ((route.local || route.remote) && request == AMDKFD_IOC_DBG_TRAP && arg) {
    auto *dbg = static_cast<kfd_ioctl_dbg_trap_args *>(arg);
    if (dbg->op == KFD_IOC_DBG_TRAP_ENABLE && static_cast<int>(dbg->enable.dbg_fd) >= 0) {
      return dispatch_input(dbg);
    }
  }
  if (route.remote && arg) {
    if (request == AMDKFD_IOC_IMPORT_DMABUF) {
      return dispatch_input(static_cast<kfd_ioctl_import_dmabuf_args *>(arg));
    }
    if (request == AMDKFD_IOC_GET_DMABUF_INFO) {
      return dispatch_input(static_cast<kfd_ioctl_get_dmabuf_info_args *>(arg));
    }
  }

  const auto dispatch_remote_ioctl = [&](const std::shared_ptr<RemoteDriver> &remote) {
    RemoteDriver::ExportedBuffer exported;
    const int result = remote->ioctl(request, arg, snapshot_local_driver, &exported);
    if (result == 0 && request == AMDKFD_IOC_EXPORT_DMABUF && arg) {
      auto *export_args = static_cast<kfd_ioctl_export_dmabuf_args *>(arg);
      InterposerContext::ExportRelease release;
      auto lifecycle = InterposerContext::ctx.lock_fd_lifecycle();
      const int fd = exported.fd.release();
      const int tracked =
          InterposerContext::ctx.track_gem_flags(release, fd, exported.mapping_flags);
      export_args->dmabuf_fd = tracked == 0 ? fd : -1;
      return kfd_ioctl_ret(tracked);
    }
    return kfd_ioctl_ret(result);
  };
  // Dispatch only on the backend that owns this descriptor. A blocked
  // daemon ioctl must never hold a snapshot of the local VM.
  {
    if (route.remote) {
      // A signal handler may exit the thread while it holds this snapshot.
      int result;
      pthread_cleanup_push(
          +[](void *arg) { static_cast<std::shared_ptr<RemoteDriver> *>(arg)->reset(); },
          &route.remote);
      result = dispatch_remote_ioctl(route.remote);
      pthread_cleanup_pop(0);
      return result;
    }
    if (const auto &drv = route.local) {
      if (request == AMDKFD_IOC_DBG_TRAP || request == AMDKFD_IOC_EXPORT_DMABUF ||
          request == AMDKFD_IOC_IMPORT_DMABUF || request == AMDKFD_IOC_GET_DMABUF_INFO ||
          request == AMDKFD_IOC_IPC_EXPORT_HANDLE || request == AMDKFD_IOC_IPC_IMPORT_HANDLE ||
          request == AMDKFD_IOC_ALLOC_MEMORY_OF_GPU || request == AMDKFD_IOC_FREE_MEMORY_OF_GPU) {
        transaction.emplace();
      }
      const auto *dmabuf_input = arg ? rocjitsu::ioctl_dmabuf_input_fd(request, arg) : nullptr;
      if (arg && (request == AMDKFD_IOC_EXPORT_DMABUF || dmabuf_input)) {
        if (auto *sim = execution_simulator(drv.get())) {
          // Pair the descriptor and metadata throughout local import
          // and export. Never hold this lock over a daemon request.
          InterposerContext::ExportRelease release;
          auto lifecycle = InterposerContext::ctx.lock_fd_lifecycle();
          if (dmabuf_input) {
            const int input = *dmabuf_input;
            if (!wait_input(lifecycle, input)) {
              return kfd_ioctl_ret(-EBUSY);
            }
            rocjitsu::PrivateKfdFd::Replacement capture;
            if (!InterposerContext::PrivateDrmFd::reserve_dup(input, -1, capture)) {
              return -1;
            }
            const int rc = drv->ioctl(request, arg);
            InterposerContext::ctx.finish_replacement(capture);
            if (rc == 0 && request == AMDKFD_IOC_IMPORT_DMABUF) {
#ifdef RJ_INTERPOSER_TEST_HOOKS
              test_fd_operation(input);
#endif
              InterposerContext::ctx.retain_kfd_import_state(
                  static_cast<kfd_ioctl_import_dmabuf_args *>(arg)->handle, *sim);
            }
            return kfd_ioctl_ret(rc);
          }
          auto *args = static_cast<kfd_ioctl_export_dmabuf_args *>(arg);
          auto state = sim->bo_state_for_handle(args->handle);
          int rc = drv->ioctl(request, arg);
          if (rc == 0) {
            rc = InterposerContext::ctx.track_gem_flags(release, static_cast<int>(args->dmabuf_fd),
                                                        sim->mapping_flags_for_handle(args->handle),
                                                        std::move(state));
            if (rc != 0) {
              args->dmabuf_fd = static_cast<uint32_t>(-1);
            }
          }
          lifecycle.unlock();
          // Releasing a stale final route can wait for all driver snapshots.
          route.local.reset();
          return kfd_ioctl_ret(rc);
        }
      }
      int result;
      pthread_cleanup_push(
          +[](void *arg) { static_cast<std::shared_ptr<LinuxKfd> *>(arg)->reset(); }, &route.local);
      result = drv->ioctl(request, arg);
      pthread_cleanup_pop(0);
      return kfd_ioctl_ret(result);
    }
  }
  // A display server can lend us a real render fd through SCM_RIGHTS. Its
  // discovery identity is aliased below, but it must never submit to hardware.
  if (_IOC_TYPE(request) == kDrmIoctlType) {
    struct stat info {};
    if (rocjitsu::stat_memory_backing(fd, &info) != 0) {
      return -1;
    }
    if (S_ISCHR(info.st_mode) && major(info.st_rdev) == 226 && minor(info.st_rdev) >= 128 &&
        !InterposerContext::in_construction) {
      auto &ctx = InterposerContext::ctx;
      auto drv = ctx.initialized() ? ctx.driver() : ctx.get_or_create();
      if (!drv || execution_simulator(drv.get())) {
        errno = ENODEV;
        return -1;
      }
    }
  }

  return InterposerContext::real().ioctl(fd, request, arg);
}

} // extern "C"

namespace {
template <typename Duplicate>
int duplicate_fd(int source, int target, Duplicate &&invoke,
                 rocjitsu::PrivateKfdFd::ForkPin *mapping = nullptr) {
  if (recursive_mutation()) {
    return -1;
  }
  DeferCancellation guard;
  if (target >= 0 && rocjitsu::PrivateKfdFd::busy(target)) {
    errno = EBUSY;
    return -1;
  }
  auto &ctx = InterposerContext::ctx;
  for (;;) {
    // Reserve outside the fd lock. Backend initialization and teardown can
    // themselves re-enter close(). A reservation pins the backend generation.
    std::optional<InterposerContext::KfdBackend> reserved;
    // Classifying an eventfd can wait under the descriptor mutex.
    // Defer exit until native cleanup owns the retained reference.
    DeferredSignals capture;
    if (ctx.backend_started()) {
      capture.block();
      if (!ctx.reserve_dup_backend(source, reserved)) {
        const bool changed = ctx.kfd_backend_of(source) != reserved;
        capture.restore();
        if (changed) {
          continue; // The last release retired the candidate during the retain.
        }
        errno = EBADF;
        return -1;
      }
    }
    InterposerContext::SourceHistory watch;
    InterposerContext::DupSource file;
    InterposerContext::DisplacedFd displaced;
    int rc = -1;
    int error = 0;
    bool retry = false;
    const bool fixed_target = target >= 0;
    rocjitsu::PrivateKfdFd::ForkPin redirect;
    auto *admission = fixed_target ? &redirect : mapping;
    std::unique_lock<std::mutex> lifecycle;
    rocjitsu::PrivateKfdFd::Replacement pending;
    int socket_pin = -1;
    std::optional<rocjitsu::PrivateKfdFd> socket_owner;
    uint64_t before = UINT64_MAX;
    bool swapping = false;
    bool published = false;
    // Native exit may skip destructors at any of the route, registry
    // or close waits. Keep the transaction in the caller of the
    // cleanup frame and transfer the socket to close exactly once.
    auto finish = [&](bool exiting) {
      if (pending.linked()) {
        capture.block();
        if (!lifecycle.owns_lock()) {
          lifecycle.lock();
        }
        // The redirect may have succeeded before a wait to reacquire
        // lifecycle. Publish the installed file on either exit path.
        // SIGSYS may have exited a native dup in the implicit close
        // after Linux installed the file. Keep an existing live target
        // route, otherwise reconcile against the file actually present.
        const bool confirmed = rc >= 0 && !swapping;
        if (swapping && rc < 0 && rocjitsu::file_identity(target) && !ctx.has_live_route(target)) {
          rc = target;
        }
        if (!published) {
          if (pending.complete()) {
            displaced = ctx.publish_fd(target, std::nullopt);
          } else if (rc >= 0) {
            displaced = ctx.publish_dup(source, rc, before, lifecycle, watch, file, reserved);
          }
          if (rc >= 0 && !fixed_target && !mapping) {
            ctx.handoff_fresh(watch, rc, file, reserved);
          }
          published = true;
        }
        // Repairing a route after thread exit cannot prove that the
        // syscall installed the source or consumed a writeback error.
        ctx.finish_source(watch, confirmed);
        ctx.finish_replacement(pending, rc >= 0);
      }
      if (socket_pin >= 0) {
        // Transfer the pin to the pending close without dropping
        // lifecycle or delivering signals in between.
        // Keep signals deferred through the private close. Linux can
        // recycle the number before it finishes a blocking close.
        capture.block();
        if (socket_owner) {
          socket_owner->release();
        }
        ctx.close_unlocked(std::exchange(socket_pin, -1), lifecycle);
      }
      // Exit can invoke finish again. Retire all counted references
      // exactly once under the mask, outside lifecycle. Only a
      // detached connection may interrupt cleanup for RPC_CLOSE.
      capture.block();
      if (lifecycle.owns_lock()) {
        lifecycle.unlock();
      }
      redirect.reset();
      ctx.retire_references(
          capture, DeferCancellation{},
          [&] {
            watch = {};
            if (reserved) {
              ctx.release_backend(*std::exchange(reserved, std::nullopt));
            }
            ctx.release_drm_file_reservation(std::exchange(file.drm, {}));
            file = {};
            // Moving an optional alone would leave it engaged.
            return ctx.reconcile_dup_target(std::exchange(displaced, {}));
          },
          exiting);
      capture.restore();
    };
    auto install_file = [&] {
      capture.block();
      lifecycle = ctx.lock_fd_lifecycle();
      if (!ctx.wait_for_fds(lifecycle, target, source, nullptr, &capture)) {
        error = EBUSY;
        return;
      }
      // A route waiter owns no private file. Count it only once it
      // can acquire an alias, and release lifecycle if fork needs us
      // to wait. Check the route again before reacquiring admission.
      if (admission && !ctx.backend_started()) {
        admission->acquire([&](auto wait) {
          capture.block();
          lifecycle.unlock();
          capture.restore();
          const bool retry = wait();
          capture.block();
          lifecycle.lock();
          ctx.wait_for_fds(lifecycle, target, source, nullptr, &capture);
          return retry;
        });
      }
      // A close or replacement may have changed even an ordinary source into
      // KFD. Retry before touching the kernel or the target in either direction.
      int identity_error = 0;
      file = ctx.dup_source(source, identity_error, watch);
      if (identity_error ||
          (file.kfd ? std::optional(file.kfd->backend) : std::nullopt) != reserved) {
        if (admission) {
          admission->reset();
        }
        retry = !identity_error;
        error = identity_error;
        return;
      }
      if (fixed_target) {
        socket_pin = ctx.pin_socket_target(source, target, capture, retry);
        if (retry) {
          return;
        }
      }
#ifdef RJ_INTERPOSER_TEST_HOOKS
      if (socket_pin >= 0)
        if (auto hook = std::exchange(borrow_hook, nullptr))
          hook(socket_pin, borrow_arg);
#endif
      if (socket_pin < 0)
        redirect.reset();
      // If the registry stalls, abandon the raw pin, unlock and
      // deliver signals before retrying from a new source snapshot.
      if (!InterposerContext::PrivateDrmFd::reserve_dup(source, target, pending, &retry)) {
        rc = -1;
      } else if (fixed_target) {
        capture.block();
        // Lifecycle protects the raw pin until reservation. Index it
        // only now, before dropping lifecycle. An interrupted waiter
        // must be able to dispose of the pin without the registry.
        if (socket_pin >= 0)
          socket_owner.emplace(socket_pin, rocjitsu::PrivateKfdFd::Mode::Busy);
        auto swap = [&](bool native, int reference = -1) {
          auto install = [&] {
            swapping = true;
            rc = invoke();
            swapping = false;
            return rc;
          };
          if (native)
            return capture.forward(install);

          // A relocation cannot release the owner locks. A returning
          // trap still belongs to the application. On exit propagate
          // a confirmed or observed installation up the owner chain.
          const auto original = rocjitsu::file_identity(target);
          // A disarmed owner leaves no private copy. When the inode
          // cannot distinguish the files, sample the old slot against
          // the reserved source before forwarding.
          using File = InterposerContext::PrivateFile;
          File old;
          if (reference < 0 && original && original == rocjitsu::file_identity(source))
            old = File::observe(target, source);
          auto abandon = [&] {
            if (swapping && rc < 0) {
              const auto now = rocjitsu::file_identity(target);
              bool changed = original && now && original != now;
              if (!changed) {
                const int ref = reference >= 0 ? reference : source;
                if (reference >= 0)
                  old = File::observe(reference, ref);
                changed = old.differs(File::observe(target, ref));
              }
              if (changed)
                rc = target;
              else
                swapping = false;
            }
            rocjitsu::interrupted_redirect = rc;
            locked_syscall = 0;
          };
          rocjitsu::with_exit_cleanup(abandon, [&] {
            locked_syscall = 1;
            capture.forward(install);
            locked_syscall = 0;
          });
          return rc;
        };
        rc = ctx.replace_fd(source, target, lifecycle, swap, pending, watch, before);
      } else {
        const auto closing = rocjitsu::PrivateKfdFd::before_open();
#ifdef RJ_INTERPOSER_TEST_HOOKS
        if (locked_dup_hook)
          std::exchange(locked_dup_hook, nullptr)(source);
#endif
        if (mapping) {
          rc = rocjitsu::PrivateKfdFd::change_private_pin(
              capture, [&] { return rocjitsu::PrivateKfdFd::install(invoke); }, retry);
        } else {
          // Fresh public duplicates can deliver SIGSYS too. Keep
          // the source reservation and reconcile any intervening
          // publication exactly as for an unlocked fixed redirect.
          before = ctx.before_publication();
          ctx.watch_source(watch, source, -1);
          lifecycle.unlock();
#ifdef RJ_INTERPOSER_TEST_HOOKS
          if (!file.tracked())
            test_fd_operation(source);
#endif
          rocjitsu::PrivateKfdFd::install([&] {
            return capture.forward([&] {
              rc = invoke();
              return rc;
            });
          });
#ifdef RJ_INTERPOSER_TEST_HOOKS
          if (rc >= 0)
            test_fd_operation(rc);
#endif
        }
        pending.returned();
        rocjitsu::PrivateKfdFd::delivered(rc, closing);
      }
      error = errno;
#ifdef RJ_INTERPOSER_TEST_HOOKS
      if (fixed_target && before == UINT64_MAX && file.drm && rc >= 0)
        test_fd_operation(target);
#endif
    };
    auto abandon = [&] { finish(true); };
    rocjitsu::with_exit_cleanup(abandon, [&] {
      install_file();
      finish(false);
    });
    if (retry) {
      continue;
    }
    if (target >= 0) {
      rocjitsu::retry_generated_tree_cleanup();
    }
    if (rc < 0) {
      errno = error;
      return rc;
    }
    return rc;
  }
}
} // namespace

extern "C" {

// Each received right occupies a newly allocated number. If a
// standard slot was already closing before the receive began, the
// close detached even if this very file came back through the socket.
static void observe_rights(const msghdr &message, uint64_t before) {
  auto *p = static_cast<const unsigned char *>(message.msg_control);
  size_t left = message.msg_controllen;
  while (p && left >= CMSG_LEN(0)) {
    cmsghdr header;
    std::memcpy(&header, p, sizeof(header));
    const size_t size = header.cmsg_len;
    if (size < CMSG_LEN(0) || size > left) {
      break;
    }
    if (header.cmsg_level == SOL_SOCKET && header.cmsg_type == SCM_RIGHTS) {
      for (size_t i = CMSG_LEN(0); size - i >= sizeof(int); i += sizeof(int)) {
        int fd;
        std::memcpy(&fd, p + i, sizeof(fd));
        rocjitsu::PrivateKfdFd::delivered(fd, before);
      }
    }
    const size_t step = CMSG_ALIGN(size);
    if (step < size || step > left) {
      break;
    }
    p += step;
    left -= step;
  }
}

RJ_INTERPOSER_EXPORT ssize_t recvmsg(int fd, msghdr *message, int flags) {
  if (recursive_mutation()) {
    return -1;
  }
  const auto &real = InterposerContext::real();
  if (!real.ready() || !real.recvmsg) {
    if (auto fn = util::lookup_symbol<decltype(&::recvmsg)>(RTLD_NEXT, "recvmsg")) {
      return fn(fd, message, flags);
    }
    errno = ENOSYS;
    return -1;
  }
  auto receive = real.recvmsg;
  const auto before = rj_owns_interposer_state() ? rocjitsu::PrivateKfdFd::before_open() : 0;
  if (!rj_owns_interposer_state()) {
    return receive(fd, message, flags);
  }
  const ssize_t result =
      rocjitsu::PrivateKfdFd::install([&] { return receive(fd, message, flags); });
  if (result >= 0 && rj_owns_interposer_state()) {
    observe_rights(*message, before);
  }
  return result;
}

RJ_INTERPOSER_EXPORT int recvmmsg(int fd, mmsghdr *messages, unsigned count, int flags,
                                  timespec *timeout) {
  if (recursive_mutation()) {
    return -1;
  }
  const auto &real = InterposerContext::real();
  if (!real.ready() || !real.recvmmsg) {
    if (auto fn = util::lookup_symbol<decltype(&::recvmmsg)>(RTLD_NEXT, "recvmmsg")) {
      return fn(fd, messages, count, flags, timeout);
    }
    errno = ENOSYS;
    return -1;
  }
  auto receive = real.recvmmsg;
  const auto before = rj_owns_interposer_state() ? rocjitsu::PrivateKfdFd::before_open() : 0;
  if (!rj_owns_interposer_state()) {
    return receive(fd, messages, count, flags, timeout);
  }
  const int result =
      rocjitsu::PrivateKfdFd::install([&] { return receive(fd, messages, count, flags, timeout); });
  if (rj_owns_interposer_state()) {
    for (int i = 0; i < result; ++i) {
      observe_rights(messages[i].msg_hdr, before);
    }
  }
  return result;
}

RJ_INTERPOSER_EXPORT int dup(int oldfd) {
  assert(InterposerContext::real().ready());
  if (!rj_owns_interposer_state()) {
    if (rj_child_refuses_fd(oldfd)) {
      return -1;
    }
    return InterposerContext::real().dup(oldfd);
  }
  return duplicate_fd(oldfd, -1, [&] { return InterposerContext::real().dup(oldfd); });
}

RJ_INTERPOSER_EXPORT int dup2(int oldfd, int newfd) {
  assert(InterposerContext::real().ready());
  if (!rj_owns_interposer_state()) {
    if (rj_child_refuses_fd(oldfd)) {
      return -1;
    }
    return static_cast<int>(syscall(SYS_dup2, oldfd, newfd));
  }
  // dup2(fd, fd) is a POSIX no-op that leaves the descriptor live; mutating
  // tracking would drop a still-open ref. Forward without touching tracking.
  if (oldfd == newfd) {
    return InterposerContext::real().dup2(oldfd, newfd);
  }
  return duplicate_fd(oldfd, newfd, [&] { return InterposerContext::real().dup2(oldfd, newfd); });
}

#ifdef SYS_dup3
RJ_INTERPOSER_EXPORT int dup3(int oldfd, int newfd, int flags) {
  assert(InterposerContext::real().ready());
  if (!rj_owns_interposer_state()) {
    if (rj_child_refuses_fd(oldfd)) {
      return -1;
    }
    return static_cast<int>(syscall(SYS_dup3, oldfd, newfd, flags));
  }
  if (oldfd == newfd) {
    return InterposerContext::real().dup3(oldfd, newfd, flags);
  }
  return duplicate_fd(oldfd, newfd,
                      [&] { return InterposerContext::real().dup3(oldfd, newfd, flags); });
}
#endif

namespace {
enum class FcntlArgKind { None, Int, Ptr };

FcntlArgKind fcntl_arg_kind(int cmd) {
  switch (cmd) {
  case F_DUPFD:
  case F_DUPFD_CLOEXEC:
  case F_SETFD:
  case F_SETFL:
  case F_SETOWN:
  case F_SETSIG:
  case F_SETLEASE:
  case F_NOTIFY:
  case F_SETPIPE_SZ:
  case F_ADD_SEALS:
    return FcntlArgKind::Int;
#ifdef F_SETLK
  case F_SETLK:
  case F_SETLKW:
#endif
#if defined(F_SETLK64) && (!defined(F_SETLK) || F_SETLK64 != F_SETLK)
  case F_SETLK64:
  case F_SETLKW64:
#endif
  case F_GETLK:
#if defined(F_GETLK64) && (!defined(F_GETLK) || F_GETLK64 != F_GETLK)
  case F_GETLK64:
#endif
#ifdef F_OFD_SETLK
  case F_OFD_SETLK:
#endif
#ifdef F_OFD_SETLKW
  case F_OFD_SETLKW:
#endif
#ifdef F_OFD_GETLK
  case F_OFD_GETLK:
#endif
#ifdef F_GETOWNER_UIDS
  case F_GETOWNER_UIDS:
#endif
#ifdef F_GET_RW_HINT
  case F_GET_RW_HINT:
#endif
#ifdef F_SET_RW_HINT
  case F_SET_RW_HINT:
#endif
#ifdef F_GET_FILE_RW_HINT
  case F_GET_FILE_RW_HINT:
#endif
#ifdef F_SET_FILE_RW_HINT
  case F_SET_FILE_RW_HINT:
#endif
    return FcntlArgKind::Ptr;
#ifdef F_SETOWN_EX
  case F_SETOWN_EX:
    return FcntlArgKind::Ptr;
#endif
#ifdef F_GETOWN_EX
  case F_GETOWN_EX:
    return FcntlArgKind::Ptr;
#endif
  default:
    return FcntlArgKind::None;
  }
}
} // namespace

namespace {
// Shared implementation for fcntl / fcntl64. The variadic third argument is
// extracted by the public entry points (which can't forward a va_list) and
// passed here already resolved. Both fcntl and fcntl64 share the same kernel
// ABI, so InterposerContext::real().fcntl services both.
int fcntl_impl(int fd, int cmd, void *ptr_arg, int int_arg) {
  FcntlArgKind kind = fcntl_arg_kind(cmd);
  if (locked_syscall) {
    if (cmd == F_GETFD || cmd == F_GETFL || cmd == F_GET_SEALS) {
      return InterposerContext::real().fcntl(fd, cmd);
    }
    if (cmd == F_ADD_SEALS) {
      errno = EBUSY;
      return -1;
    }
  }
  if (cmd == F_GETFL || cmd == F_GET_SEALS || cmd == F_ADD_SEALS) {
    if (rocjitsu::is_memory_backing_token(fd)) {
      if (cmd != F_GETFL && !rj_owns_interposer_state() && rocjitsu::is_file_backing_token(fd)) {
        errno = EPERM;
        return -1;
      }
      return rocjitsu::fcntl_memory_backing(fd, cmd, int_arg);
    }
  }
  // Gate here rather than in fcntl()/fcntl64(): both funnel through this, and the
  // F_DUPFD paths below touch inherited dup and DRM tracking.
  if (!rj_owns_interposer_state()) {
    // Two ways to launder hardware authority past exec, not one: duplicating the
    // descriptor, OR clearing FD_CLOEXEC on the descriptor already held, which needs
    // no duplication at all. Ordinary fcntl queries on an inherited fd are harmless
    // and must keep working, so only these are gated.
    const bool duplicates = (cmd == F_DUPFD || cmd == F_DUPFD_CLOEXEC);
    const bool launders_across_exec = (cmd == F_SETFD && (int_arg & FD_CLOEXEC) == 0);
    if ((duplicates || launders_across_exec) && rj_child_refuses_fd(fd)) {
      return -1;
    }
    if (kind == FcntlArgKind::Ptr) {
      return InterposerContext::real().fcntl(fd, cmd, ptr_arg);
    }
    if (kind == FcntlArgKind::Int) {
      return InterposerContext::real().fcntl(fd, cmd, int_arg);
    }
    return InterposerContext::real().fcntl(fd, cmd);
  }
  if (cmd == F_GETFD && fd >= 0) {
    // A later SCM_RIGHTS receipt can restore the very same pipe.
    // Preserve evidence of a vacancy before returning it to the caller.
    const auto before = rocjitsu::PrivateKfdFd::before_open();
    const int result = InterposerContext::real().fcntl(fd, cmd);
    if (result < 0 && errno == EBADF) {
      rocjitsu::PrivateKfdFd::retire_detached(fd, before);
      errno = EBADF;
    }
    return result;
  }
  if (cmd == F_DUPFD || cmd == F_DUPFD_CLOEXEC) {
    return duplicate_fd(fd, -1, [&] { return InterposerContext::real().fcntl(fd, cmd, int_arg); });
  }
  switch (kind) {
  case FcntlArgKind::Int:
    return InterposerContext::real().fcntl(fd, cmd, int_arg);
  case FcntlArgKind::Ptr:
    return InterposerContext::real().fcntl(fd, cmd, ptr_arg);
  case FcntlArgKind::None:
  default:
    return InterposerContext::real().fcntl(fd, cmd, 0L);
  }
}
} // namespace

RJ_INTERPOSER_EXPORT int fcntl(int fd, int cmd, ...) {
  assert(InterposerContext::real().ready());
  va_list ap;
  va_start(ap, cmd);
  FcntlArgKind kind = fcntl_arg_kind(cmd);
  void *ptr_arg = nullptr;
  int int_arg = 0;
  if (kind == FcntlArgKind::Ptr) {
    ptr_arg = va_arg(ap, void *);
  } else if (kind == FcntlArgKind::Int) {
    int_arg = va_arg(ap, int);
  }
  va_end(ap);
  return fcntl_impl(fd, cmd, ptr_arg, int_arg);
}

// libdrm_amdgpu imports fcntl64@GLIBC_2.28 (not fcntl), so it must be
// interposed separately or libdrm's F_DUPFD_CLOEXEC on the render fd bypasses
// our dup tracking and subsequent ioctls land on an untracked fd.
RJ_INTERPOSER_EXPORT int fcntl64(int fd, int cmd, ...) {
  assert(InterposerContext::real().ready());
  va_list ap;
  va_start(ap, cmd);
  FcntlArgKind kind = fcntl_arg_kind(cmd);
  void *ptr_arg = nullptr;
  int int_arg = 0;
  if (kind == FcntlArgKind::Ptr) {
    ptr_arg = va_arg(ap, void *);
  } else if (kind == FcntlArgKind::Int) {
    int_arg = va_arg(ap, int);
  }
  va_end(ap);
  return fcntl_impl(fd, cmd, ptr_arg, int_arg);
}

// libdrm and any translation unit built with _FILE_OFFSET_BITS=64 bind mmap64, not
// mmap, exactly as they bind fcntl64 rather than fcntl. Exporting only mmap would let
// those calls bypass the child real-GPU refusal, local/remote KFD routing, per-file
// DRM lease routing, and doorbell/daemon shared-memory handling. Both symbols share
// one implementation so the two can never drift.
static void *mmap_with_dump_policy(void *addr, size_t length, int prot, int flags, int fd,
                                   off_t offset);

RJ_INTERPOSER_EXPORT void *mmap(void *addr, size_t length, int prot, int flags, int fd,
                                off_t offset) {
  return mmap_with_dump_policy(addr, length, prot, flags, fd, offset);
}

RJ_INTERPOSER_EXPORT void *mmap64(void *addr, size_t length, int prot, int flags, int fd,
                                  off64_t offset) {
  // off_t is 64-bit on the supported target, so this is a width-preserving forward.
  // The static_assert makes a narrower off_t a build failure rather than a silent
  // offset truncation.
  static_assert(sizeof(off_t) == sizeof(off64_t),
                "mmap64 would truncate its offset: off_t is narrower than off64_t");
  return mmap_with_dump_policy(addr, length, prot, flags, fd, static_cast<off_t>(offset));
}

static void *mmap_impl(void *addr, size_t length, int prot, int flags, int fd, off_t offset,
                       int pin_error, uint64_t &generation, DeferredSignals &signals) {
  if (!InterposerContext::real().ready() || !InterposerContext::real().mmap) {
    return raw_mmap_syscall(addr, length, prot, flags, fd, offset);
  }
  if (!rj_owns_interposer_state()) {
    if (rj_child_refuses_fd(fd)) {
      return MAP_FAILED;
    }
    if (!(flags & MAP_ANONYMOUS) && fd >= 0 && rocjitsu::is_file_backing_token(fd)) {
      errno = EPERM;
      return MAP_FAILED;
    }
    // A forked child owns none of this state, and the mapping lock is inherited
    // like any other: its holder may not exist here. Straight to libc.
    return rocjitsu::map_memory_backing(addr, length, prot, flags, fd, offset);
  }

  assert(InterposerContext::real().ready());
  // Lookup itself may wait for a private file while holding the descriptor
  // mutex. Protect capture as well as dispatch and release of the snapshots.
  const bool fixed = (flags & MAP_FIXED) != 0;
  if (fd >= 0 || fixed) {
    signals.block();
  }
  {
    auto route = InterposerContext::ctx.lookup_kfd(fd);
    if (route.error) {
      errno = route.error;
      return MAP_FAILED;
    }
    if (route.local) {
      return mmap_local_driver(route.local, addr, length, prot, flags, offset);
    }
    if (route.remote) {
      return route.remote->mmap(addr, length, prot, flags, offset, snapshot_local_driver);
    }

    // A tracked DRM fd routes by the backend ITS FILE leased, not by "remote if any
    // remote is live" -- the file's lease is the authority on which backend owns it.
    // The reservation also keeps that lease alive and the file's identity pinned
    // across the dispatch, so a racing close cannot retire the backend or detach the
    // file mid-call.
    if (fd >= 0) {
      if (auto drm_file = InterposerContext::ctx.reserve_drm_file(fd)) {
        InterposerContext::DrmFileReservation held(InterposerContext::ctx, drm_file);
        if (static_cast<uint64_t>(offset) >= InterposerContext::kGemMmapOffsetBase) {
          return InterposerContext::ctx.mmap_gem(
              drm_file, addr, length, prot, flags, offset,
              [&](size_t extent, auto &&bare_mapping_change) {
                if (!(flags & MAP_FIXED) || !addr) {
                  return with_host_mapping_held(bare_mapping_change);
                }
                const std::array replaced{
                    std::pair{reinterpret_cast<uint64_t>(addr), static_cast<uint64_t>(extent)}};
                return with_svm_host_vma_update(
                    replaced, MAP_FAILED, [&](DeferredSignals &) { return bare_mapping_change(); });
              });
        }
        const auto &lease = drm_file->backend_lease;
        // BOTH branches dispatch inside the reservation. Holding a shared_ptr keeps
        // the object allocated but not OPERATIONAL: if the reservation were released
        // first and a racing final close made it the last reference, the lease would
        // run release_remote_open(), RemoteDriver::close() would drop the RPC
        // socket, and this mmap would then execute against a closed connection.
        // Keeping the lease alive across the call is the whole point of it.
        if (const auto &local = lease.local()) {
          return mmap_local_driver(local, addr, length, prot, flags, offset);
        }
        if (const auto &remote = lease.remote()) {
          return remote->mmap(addr, length, prot, flags, offset, snapshot_local_driver);
        }
      }
    }
  }

  if (fd < 0 && (flags & MAP_FIXED) && prot != PROT_NONE && addr) {
    if (auto remote = InterposerContext::ctx.remote()) {
      if (auto result =
              remote->map_anonymous_backing(addr, length, prot, flags, snapshot_local_driver)) {
        return *result;
      }
    }
  }
  auto map = [&] {
    return with_host_mapping_held([&] {
      // A pinned token can still need the registry to reopen its backing.
      // Finish the file transaction and transfer its result before unmasking.
      const bool file = fd >= 0 && !(flags & MAP_ANONYMOUS);
      const bool native = !file || !rocjitsu::is_memory_backing_token(fd);
      if (file) {
        signals.block(native);
      }
      generation = rocjitsu::host_mapping_lock().generation();
      auto invoke = [&] {
        return rocjitsu::map_memory_backing(addr, length, prot, flags, fd, offset);
      };
      // Fixed replacements can still hold the lookup mask. Allow
      // a synchronous trap only after arming all view and lock cleanup.
      return fixed && native ? signals.forward(invoke) : invoke();
    });
  };
  const bool wrapped = pin_error == EMFILE && rocjitsu::is_file_backing_token(fd);
  auto local = fixed ? InterposerContext::ctx.driver() : nullptr;
  auto remote = fixed ? InterposerContext::ctx.remote() : nullptr;
  if (!local && !remote && !wrapped) {
    // With no driver or worker to release, the wait for the host mapping
    // lock can be interrupted. The caller still owns the pin cleanup.
    signals.restore();
    return map();
  }

  // At capacity, pin the source in an independent file table. A
  // wrapped file also needs two reply slots to resolve the backing.
  // Inspect and map that same file without any shared-table opens.
  std::optional<rocjitsu::FixedMappingExtent> extent;
  int resolved = -1;
  const auto target = reinterpret_cast<uintptr_t>(addr);
  rocjitsu::IsolatedFileTable worker(target, fixed ? length : 0);
  using Replacement = rocjitsu::PrivateKfdFd::Replacement;
  Replacement caller_source(Replacement::Source::Stable);
  if (!pin_error) {
    extent = rocjitsu::fixed_mapping_extent(length, flags, fd);
    if (!extent) {
      return MAP_FAILED;
    }
  } else {
    if (pin_error != EMFILE) {
      errno = pin_error;
      return MAP_FAILED;
    }
    const auto identity = rocjitsu::file_identity(fd);
    if (!identity) {
      return MAP_FAILED;
    }
    // The worker masks application signals. A handled mmap trap must
    // run on the requesting thread. Reserve the original descriptor
    // across extent lookup and mapping when seccomp may trap.
    struct sigaction action {};
    if (fixed && !wrapped && prctl(PR_GET_SECCOMP, 0, 0, 0, 0) != 0 &&
        sigaction(SIGSYS, nullptr, &action) == 0 && action.sa_handler != SIG_DFL &&
        action.sa_handler != SIG_IGN && !rocjitsu::is_memory_backing_token(fd)) {
      auto &ctx = InterposerContext::ctx;
      auto lifecycle = ctx.lock_fd_lifecycle();
      if (ctx.closing(fd) || Replacement::blocks(-1, fd)) {
        errno = EAGAIN;
        return MAP_FAILED;
      }
      if (!InterposerContext::PrivateDrmFd::reserve_dup(fd, -1, caller_source)) {
        return MAP_FAILED;
      }
      if (rocjitsu::file_identity(fd) != identity) {
        ctx.finish_replacement(caller_source);
        errno = EAGAIN;
        return MAP_FAILED;
      }
      lifecycle.unlock();
      extent = rocjitsu::fixed_mapping_extent(length, flags, fd);
      if (!extent) {
        const int error = errno;
        lifecycle.lock();
        ctx.finish_replacement(caller_source);
        errno = error;
        return MAP_FAILED;
      }
    } else {
      int error = worker.start(fd);
      if (!error) {
        error = worker.call([&] {
          if (rocjitsu::file_identity(fd) != identity ||
              rocjitsu::is_file_backing_token(fd) != wrapped) {
            return EAGAIN;
          }
          if (wrapped) {
            resolved = rocjitsu::resolve_isolated_file_token(fd);
            if (resolved < 0) {
              return errno;
            }
          }
          extent = rocjitsu::fixed_mapping_extent(length, flags, wrapped ? resolved : fd);
          if (!extent) {
            return errno;
          }
          return fixed && worker.overlaps(target, extent->length) ? ENOMEM : 0;
        });
      }
      if (error) {
        errno = error;
        return MAP_FAILED;
      }
    }
  }
  auto stable_map = [&] {
    if (!pin_error) {
      return map();
    }
    if (caller_source.linked()) {
      void *result = map();
      if (result != MAP_FAILED && rocjitsu::kmd::is_device_memory_backing(fd)) {
        InterposerContext::real().madvise(result, length, MADV_DONTDUMP);
      }
      return result;
    }
    return with_host_mapping_held([&] {
      generation = rocjitsu::host_mapping_lock().generation();
      void *result = MAP_FAILED;
      const int error = worker.call([&] {
        result = rocjitsu::map_memory_backing(addr, length, prot, flags, fd, offset, resolved);
        if (result == MAP_FAILED) {
          return errno;
        }
        if (rocjitsu::kmd::is_device_memory_backing(fd)) {
          InterposerContext::real().madvise(result, length, MADV_DONTDUMP);
        }
        return 0;
      });
      if (error) {
        errno = error;
      }
      return result;
    });
  };
  if (!fixed) {
    return stable_map();
  }
  auto replace = [&] {
    return local ? local->replace_client_views(addr, *extent, std::ref(stable_map)) : stable_map();
  };
  void *mapped = MAP_FAILED;
  auto finish = [&] {
    const int saved = errno;
    if (caller_source.linked()) {
      auto lifecycle = InterposerContext::ctx.lock_fd_lifecycle();
      InterposerContext::ctx.finish_replacement(caller_source);
    }
    worker.reset();
    local.reset();
    remote.reset();
    errno = saved;
  };
  rocjitsu::with_native_cleanup(finish, [&] {
    if (!remote) {
      mapped = replace();
      return;
    }
    const std::array replaced{
        std::pair{reinterpret_cast<uint64_t>(addr), uint64_t{extent->length}}};
    const auto apply = [&] {
      mapped = replace();
      return mapped != MAP_FAILED;
    };
    remote->run_host_vma_replacement(replaced, std::cref(apply));
  });
  return mapped;
}

static void discard_mapping(void *addr, size_t length, int flags, int pinned, uint64_t generation);

static void *mmap_with_dump_policy(void *addr, size_t length, int prot, int flags, int fd,
                                   off_t offset) {
  if (InterposerContext::real().ready() && recursive_mutation()) {
    return MAP_FAILED;
  }
  uint64_t generation = 0;
  void *mapped = MAP_FAILED;
  const auto apply = [&](int source, int pin_error) {
    DeferredSignals signals;
    mapped = mmap_impl(addr, length, prot, flags, source, offset, pin_error, generation, signals);
    signals.restore();
  };
  if (fd < 0 || (flags & MAP_ANONYMOUS) || !InterposerContext::real().ready() ||
      !rj_owns_interposer_state()) {
    apply(fd, 0);
    return mapped;
  }

  // Pin both the file object and its simulated-driver metadata for the whole
  // operation. The caller may close and reuse its descriptor as soon as mmap
  // enters the kernel; classification must still describe the mapped file.
  // mmap is not a cancellation point. In particular, its internal close
  // must drop the counted route even when cancellation is already pending.
  DeferCancellation guard;
  rocjitsu::PrivateKfdFd::ForkPin mapping;
  rocjitsu::PrivateKfdFd pin(rocjitsu::PrivateKfdFd::Mode::Busy);
  // Arm cleanup before duplicate_fd admits the mapping. The alias
  // can already be live even if the duplicate hasn't returned yet.
  auto finish = [&](bool exiting) {
    const int saved = errno;
    if (pin) {
      DeferredSignals retiring;
      retiring.block();
      close_owned_fd(pin.get(), DeferCancellation{}, &pin, &retiring, exiting);
      retiring.restore();
    }
    mapping.reset();
    errno = saved;
  };
  auto abandon = [&] {
    // A thread exiting during alias retirement never returns the new
    // address to its caller. Another thread can already have replaced
    // a caller-selected range, including MAP_FIXED_NOREPLACE or a hint.
    if (mapped != MAP_FAILED && generation && !addr &&
        !(flags & (MAP_FIXED | MAP_FIXED_NOREPLACE))) {
      discard_mapping(mapped, length, flags, pin.get(), generation);
    }
    finish(true);
  };
  rocjitsu::with_exit_cleanup(abandon, [&] {
    const int pinned = duplicate_fd(fd, -1, [&] { return pin.pin(fd); }, &mapping);
    if (pinned < 0) {
      mapping.reset();
      // Linux reports EINVAL for an out-of-range F_DUPFD minimum,
      // even if the source predates a reduction of the soft limit.
      if (errno == EINVAL) {
        struct rlimit limit {};
        if (getrlimit(RLIMIT_NOFILE, &limit) == 0 &&
            limit.rlim_cur <= rocjitsu::PrivateKfdFd::kFirstPrivate) {
          errno = EMFILE;
        } else {
          errno = EINVAL;
        }
      }
      // Advice can be skipped under descriptor exhaustion. Pass the error
      // through so a fixed mapping that needs the file's extent can refuse.
      if (errno != EMFILE && errno != ENFILE) {
        return;
      }
      apply(fd, errno);
      return;
    }

    apply(pinned, 0);
    const int mmap_errno = errno;
#ifdef RJ_INTERPOSER_TEST_HOOKS
    if (auto hook = std::exchange(borrow_hook, nullptr))
      hook(pinned, borrow_arg);
#endif
    if (mapped != MAP_FAILED && rocjitsu::kmd::is_device_memory_backing(pinned)) {
      // Device memory belongs in ROCr's GPU core, whose filter decides which
      // regions to save, rather than also appearing in the host core.
      InterposerContext::real().madvise(mapped, length, MADV_DONTDUMP);
    }
    errno = mmap_errno;
    finish(false);
  });
  return mapped;
}

RJ_INTERPOSER_EXPORT int mprotect(void *addr, size_t length, int prot) {
  assert(InterposerContext::real().ready());
  if (recursive_mutation()) {
    return -1;
  }
  if (!rj_owns_interposer_state()) {
    return InterposerContext::real().mprotect(addr, length, prot);
  }
  {
    auto drv = InterposerContext::ctx.driver();
    if (drv && drv->is_doorbell_range(addr, length)) {
      errno = EPERM;
      return -1;
    }
  }
  return with_host_mapping_held(
      [&] { return InterposerContext::real().mprotect(addr, length, prot); });
}

RJ_INTERPOSER_EXPORT int madvise(void *addr, size_t length, int advice) {
  assert(InterposerContext::real().ready());
  if (recursive_mutation()) {
    return -1;
  }
  if (!rj_owns_interposer_state()) {
    return InterposerContext::real().madvise(addr, length, advice);
  }
  const bool high_gpu_address = reinterpret_cast<uintptr_t>(addr) >= 0x1000000000ULL;
  if (advice == MADV_HUGEPAGE && high_gpu_address) {
    return 0;
  }
  if (advice == MADV_DONTFORK && high_gpu_address) {
    if (InterposerContext::ctx.driver_is_simulated()) {
      return 0;
    }
  }
  return InterposerContext::real().madvise(addr, length, advice);
}

static size_t host_mapping_page_size(uintptr_t address,
                                     rocjitsu::IsolatedFileTable *worker = nullptr,
                                     bool recheck = false) {
  if (!may_start_hugetlb(address)) {
    return static_cast<size_t>(::getpagesize());
  }
  auto inspect = [&](const char *path, const auto &read) {
    return rocjitsu::read_proc_file(path, read, O_RDONLY | O_CLOEXEC, worker, recheck);
  };
  size_t page = 0;
  inspect("/proc/self/maps", [&](rocjitsu::ProcReader fd) {
#ifdef RJ_INTERPOSER_TEST_HOOKS
    test_fd_operation(fd.fd());
#endif
    struct procmap_query query {};
    query.size = sizeof(query);
    query.query_addr = address;
    if (fd.invoke(SYS_ioctl, PROCMAP_QUERY, &query) == 0)
      page = query.vma_page_size;
    return 0;
  });
  if (page) {
    return page;
  }
  // Older kernels expose the same kernel page size in smaps.
  const int error = inspect("/proc/self/smaps", [&](rocjitsu::ProcReader smaps) {
#ifdef RJ_INTERPOSER_TEST_HOOKS
    test_fd_operation(smaps.fd());
#endif
    // Only the prefix of each line is relevant. Do not allocate (including
    // stdio buffers) here: allocator mmap can re-enter the host mapping lock.
    char chunk[4096], prefix[128];
    size_t used = 0;
    size_t kib = 0;
    bool match = false;
    while (!kib) {
      const auto n = smaps.invoke(SYS_read, chunk, sizeof(chunk));
      if (n < 0 && errno == EINTR) {
        continue;
      }
      if (n <= 0) {
        break;
      }
      for (long i = 0; i < n; ++i) {
        if (chunk[i] != '\n') {
          if (used < sizeof(prefix)) {
            prefix[used++] = chunk[i];
          }
          continue;
        }
        std::string_view line(prefix, used);
        const char *end = prefix + used;
        used = 0;
        uintptr_t lo, hi;
        auto start = std::from_chars(prefix, end, lo, 16);
        if (start.ec == std::errc{} && start.ptr != end && *start.ptr == '-') {
          auto stop = std::from_chars(start.ptr + 1, end, hi, 16);
          match = stop.ec == std::errc{} && lo <= address && address < hi;
        } else if (match && line.starts_with("KernelPageSize:")) {
          const auto digit = line.find_first_of("0123456789");
          if (digit != line.npos && std::from_chars(prefix + digit, end, kib).ec == std::errc{}) {
            break;
          }
        }
      }
    }
    if (!kib || kib > SIZE_MAX / 1024)
      return EFAULT;
    page = kib * 1024;
    return 0;
  });
  if (error) {
    errno = error;
  }
  return page;
}

// Hugetlb rejects a partial unmap. Inspect the extent only on that
// error: even an aligned ordinary mmap must not wait on a filesystem
// server for fstatfs. The alias may be gone if exit interrupted close.
static void discard_mapping(void *addr, size_t length, int flags, int pinned, uint64_t generation) {
  const auto start = reinterpret_cast<uintptr_t>(addr);
  // Even a kernel-selected address may be in a known sparse range.
  // A bare map records the layout generation under the exclusive lock.
  // Each attempt to unmap takes that lock and increments it once.
  // If anything intervened, keep the view instead of risking a new one.
  auto unmap = [&](size_t bytes) {
    const std::array range{std::pair{static_cast<uint64_t>(start), static_cast<uint64_t>(bytes)}};
    return with_svm_host_vma_update(range, -1, [&](DeferredSignals &) {
      if (rocjitsu::host_mapping_lock().generation() != ++generation) {
        errno = EBUSY;
        return -1;
      }
      return InterposerContext::real().munmap(addr, bytes);
    });
  };
  if (unmap(length) == 0 || errno != EINVAL || !may_start_hugetlb(start)) {
    return;
  }
  if (pinned >= 0) {
    if (auto extent = rocjitsu::fixed_mapping_extent(length, flags, pinned)) {
      if (extent->hugetlb && extent->length > length) {
        unmap(extent->length);
      }
      return;
    }
  }
  const size_t page = host_mapping_page_size(start);
  if (page > static_cast<size_t>(getpagesize()) && start % page == 0 && length % page != 0 &&
      length <= SIZE_MAX - (page - 1)) {
    unmap(((length + page - 1) / page) * page);
  }
}

static void *remap_pages(void *old_address, size_t old_size, size_t new_size, int flags,
                         void *new_address) {
  const auto old_va = reinterpret_cast<uint64_t>(old_address);
  const auto target = flags & MREMAP_FIXED ? reinterpret_cast<uintptr_t>(new_address) : old_va;
  rocjitsu::IsolatedFileTable worker(target, new_size);
  auto perform = [&]() -> void * {
    const size_t page = host_mapping_page_size(old_va, &worker);
    if (!page) {
      return MAP_FAILED;
    }
    if (old_size > SIZE_MAX - (page - 1) || new_size > SIZE_MAX - (page - 1)) {
      errno = EINVAL;
      return MAP_FAILED;
    }
    const size_t old_rounded = ((old_size + page - 1) / page) * page;
    const size_t new_rounded = ((new_size + page - 1) / page) * page;
    if (worker.overlaps(target, new_rounded) || worker.overlaps(old_va, old_rounded)) {
      errno = ENOMEM;
      return MAP_FAILED;
    }
    std::array<std::pair<uint64_t, uint64_t>, 2> replaced{};
    // A clone takes its file and offset from the first VMA. Adjacent
    // source VMAs are untouched even if the clone extends beyond that VMA.
    replaced[0] = {old_va, old_size ? old_rounded : page};
    if (flags & MREMAP_FIXED) {
      replaced[1] = {reinterpret_cast<uint64_t>(new_address), new_rounded};
    }
#ifdef RJ_INTERPOSER_TEST_HOOKS
    if (auto hook = std::exchange(preflight_hook, nullptr))
      hook(rocjitsu::PrivateKfdFd::fork_pending, preflight_arg);
#endif
    rocjitsu::RemoteDriver::HostRemap change{old_va, 0, old_rounded, new_rounded,
                                             bool(flags & (MREMAP_FIXED | kMremapDontunmapFlag))};
    return with_svm_host_vma_update(
        replaced, MAP_FAILED,
        [&](DeferredSignals &signals) {
          // The source could have changed since preflight. Check under the host
          // mapping lock before letting the kernel use a different granularity.
          if (may_start_hugetlb(old_va) && host_mapping_page_size(old_va, &worker, true) != page) {
            errno = EAGAIN;
            return MAP_FAILED;
          }
          void *mapped = signals.forward([&] {
            return InterposerContext::real().mremap(old_address, old_size, new_size, flags,
                                                    new_address);
          });
          if (mapped != MAP_FAILED) {
            change.target = reinterpret_cast<uint64_t>(mapped);
            replaced = {};
            if (mapped != old_address) {
              if (!(flags & kMremapDontunmapFlag)) {
                replaced[0] = {old_va, old_rounded};
              }
              replaced[1] = {reinterpret_cast<uint64_t>(mapped), new_rounded};
            } else if (new_rounded < old_rounded) {
              replaced[0] = {old_va + new_rounded, old_rounded - new_rounded};
            }
          }
          return mapped;
        },
        &change);
  };
  return may_start_hugetlb(old_va) ? worker.run(perform) : perform();
}

/// @brief mremap moves or resizes an existing mapping, so it can pull an
/// identity page out from under an in-flight emulated atomic exactly as munmap
/// and mprotect can. Check both the source and any fixed destination.
RJ_INTERPOSER_EXPORT void *mremap(void *old_address, size_t old_size, size_t new_size, int flags,
                                  ...) {
  if (InterposerContext::real().ready() && recursive_mutation()) {
    return MAP_FAILED;
  }
  void *new_address = nullptr;
  if (flags & MREMAP_FIXED) {
    va_list ap;
    va_start(ap, flags);
    new_address = va_arg(ap, void *);
    va_end(ap);
  }
  if (!InterposerContext::real().ready() || !InterposerContext::real().mremap) {
    return raw_mremap_syscall(old_address, old_size, new_size, flags, new_address);
  }
  if (!rj_owns_interposer_state()) {
    return InterposerContext::real().mremap(old_address, old_size, new_size, flags, new_address);
  }
  const auto remap = [&] {
    return InterposerContext::real().mremap(old_address, old_size, new_size, flags, new_address);
  };
  const size_t base_page = static_cast<size_t>(::getpagesize());
  if (old_size && new_size && (old_size - 1) / base_page == (new_size - 1) / base_page &&
      (flags == 0 || flags == MREMAP_MAYMOVE)) {
    // The kernel still validates the request, but no mapping can change.
    return with_host_mapping_held(remap);
  }
  const auto old_va = reinterpret_cast<uint64_t>(old_address);
  // Keep a single admission across preflight and the locked recheck.
  // Neither nested proc query may wait for a fork draining this remap.
  rocjitsu::PrivateKfdFd::ForkPin mapping;
  void *result;
  mapping.run(may_start_hugetlb(old_va) && !InterposerContext::ctx.backend_started(),
              [&] { result = remap_pages(old_address, old_size, new_size, flags, new_address); });
  return result;
}

RJ_INTERPOSER_EXPORT void *shmat(int shmid, const void *addr, int flags) noexcept {
  if (InterposerContext::real().ready() && recursive_mutation()) {
    return MAP_FAILED;
  }
  if (!InterposerContext::real().ready() || !InterposerContext::real().shmat) {
    return reinterpret_cast<void *>(syscall(SYS_shmat, shmid, addr, flags));
  }
  if (!rj_owns_interposer_state()) {
    return InterposerContext::real().shmat(shmid, addr, flags);
  }
  const auto attach = [&] { return InterposerContext::real().shmat(shmid, addr, flags); };
  if (!addr || !(flags & SHM_REMAP)) {
    return with_host_mapping_held(attach);
  }
  struct shmid_ds info {};
  if (::shmctl(shmid, IPC_STAT, &info) != 0) {
    return MAP_FAILED;
  }
  auto base = reinterpret_cast<uint64_t>(addr);
  if (flags & SHM_RND) {
    base -= base % static_cast<uint64_t>(SHMLBA);
  }
  size_t length = info.shm_segsz;
  const auto detach = [](void *mapping) {
    const int error = errno;
    with_host_mapping_held([&] { return InterposerContext::real().shmdt(mapping); });
    errno = error;
  };
  std::unique_ptr<void, decltype(detach)> pin(nullptr, detach);
  if (may_start_hugetlb(base)) {
    // IPC_STAT omits huge-page padding. Keep the probe attached through
    // the real shmat since shm_rmid_forced can destroy a segment at last
    // detach. Never leave a probe in the destination during replacement.
    const auto probe = [&]() {
      return with_host_mapping_held(
          [&] { return InterposerContext::real().shmat(shmid, nullptr, SHM_RDONLY); });
    };
    void *mapping = probe();
    if (mapping == MAP_FAILED) {
      return MAP_FAILED;
    }
    pin.reset(mapping);
    const size_t page = host_mapping_page_size(reinterpret_cast<uintptr_t>(mapping));
    if (!page) {
      return MAP_FAILED;
    }
    if (length > SIZE_MAX - (page - 1)) {
      errno = EINVAL;
      return MAP_FAILED;
    }
    length = ((length + page - 1) / page) * page;
    const auto overlaps = [&](const void *address) {
      const auto va = reinterpret_cast<uintptr_t>(address);
      return (va < base ? base - va : va - base) < length;
    };
    if (overlaps(mapping)) {
      void *other = probe();
      if (other == MAP_FAILED) {
        return MAP_FAILED;
      }
      pin.reset(other);
      if (overlaps(other)) {
        errno = EAGAIN;
        return MAP_FAILED;
      }
    }
  }
  const std::array replaced{std::pair{base, static_cast<uint64_t>(length)}};
  auto abandon = [&] { pin.reset(); };
  void *result;
  rocjitsu::with_exit_cleanup(abandon, [&] {
    result = with_svm_host_vma_update(
        replaced, MAP_FAILED, [&](DeferredSignals &signals) { return signals.forward(attach); });
  });
  return result;
}

RJ_INTERPOSER_EXPORT int shmdt(const void *addr) noexcept {
  if (InterposerContext::real().ready() && recursive_mutation()) {
    return -1;
  }
  if (!InterposerContext::real().ready() || !InterposerContext::real().shmdt) {
    return static_cast<int>(syscall(SYS_shmdt, addr));
  }
  if (!rj_owns_interposer_state()) {
    return InterposerContext::real().shmdt(addr);
  }
  return with_host_mapping_held([&] { return InterposerContext::real().shmdt(addr); });
}

RJ_INTERPOSER_EXPORT int munmap(void *addr, size_t length) {
  if (InterposerContext::real().ready() && recursive_mutation()) {
    return -1;
  }
  if (!InterposerContext::real().ready() || !InterposerContext::real().munmap) {
    return raw_munmap_syscall(addr, length);
  }
  if (!rj_owns_interposer_state()) {
    return InterposerContext::real().munmap(addr, length);
  }

  assert(InterposerContext::real().ready());
  auto libc_result = [](int result) {
    if (result < 0) {
      errno = -result;
      return -1;
    }
    return result;
  };
  // Keep each driver-owned unmap and its snapshot release together,
  // including doorbells that bypass the bare SVM update below.
  DeferredSignals signals;
  int ret = -ENOENT;
  if (auto remote = InterposerContext::ctx.remote()) {
    signals.block();
    ret = remote->munmap(addr, length, snapshot_local_driver);
  }
  if (ret == -ENOENT) {
    if (auto drv = InterposerContext::ctx.driver()) {
      signals.block();
      ret = munmap_local_driver(drv, addr, length, InterposerContext::ctx.remote());
    }
  }
  signals.restore();
  if (ret != -ENOENT) {
    return libc_result(ret);
  }
  const std::array replaced{
      std::pair{reinterpret_cast<uint64_t>(addr), static_cast<uint64_t>(length)}};
  return with_svm_host_vma_update(replaced, -1, [&](DeferredSignals &native) {
    return native.forward([&] { return InterposerContext::real().munmap(addr, length); });
  });
}

} // extern "C"

// File, directory and pipe streams can all detach a number inside libc.
// Gate only pending-slot creation, never hold the registry while flushing.
template <class Stream, class Number>
static int close_native_stream(Stream *stream, Number number, int (*fn)(Stream *),
                               const char *name) {
  if (recursive_mutation()) {
    return -1;
  }
  if (!fn) {
    fn = util::lookup_symbol<decltype(fn)>(RTLD_NEXT, name);
  }
  if (!InterposerContext::real().ready() || InterposerContext::in_construction ||
      !rj_owns_interposer_state()) {
    return fn(stream);
  }
  const int saved = errno;
  const int fd = number(stream);
  errno = saved;
  if (fd < 0) {
    return fn(stream);
  }
  auto &ctx = InterposerContext::ctx;
  int flush_error = 0;
  if constexpr (std::is_same_v<Stream, FILE>) {
    if (fd < rocjitsu::PrivateKfdFd::kFirstPrivate) {
      // A full pipe must not block unrelated GPU allocations. Drain
      // buffered output before announcing a possible slot detachment.
      // Leave input buffers alone. libc owns the FILE after the close.
      DeferCancellation guard;
      DeferredSignals signals;
      signals.block();
#ifdef __GLIBC__
      // A previous numeric close may already have detached this FILE.
      // Never let a delayed flush or close reach a new owner of its slot.
      // glibc skips file cleanup for -1. INT_MAX is outside Linux's
      // descriptor range and preserves EBADF and native list cleanup.
      const bool detached = rocjitsu::PrivateKfdFd::vacant(fd);
#endif
      // The lock holder may need a signal on this thread to make
      // progress. Defer delivery only for each ownership transition.
      while (ftrylockfile(stream) != 0) {
        signals.restore();
        const int prior = errno;
        const timespec pause{0, 1'000'000};
        syscall(SYS_nanosleep, &pause, nullptr);
        errno = prior;
        signals.block();
      }
      auto unlock = [&] { funlockfile(stream); };
#ifdef __GLIBC__
      if (detached) {
        stream->_fileno = std::numeric_limits<int>::max();
        unlock();
        signals.restore();
        return fn(stream);
      }
#endif
      if (__fpending(stream) &&
          guard.allow(signals, [&] { return fflush(stream); }, unlock) == EOF) {
        flush_error = errno;
      }
      unlock();
      signals.restore();
    }
  }
  uint64_t serial = 0;
  with_deferred_signals([&] { serial = ctx.publication(fd); });
  bool called = false;
  int result = -1, error = 0, retired = 0;
  InterposerContext::StreamRelease release;
  auto finish = [&] {
    const int rc = ctx.finish_stream_release(fd, release);
    if (!retired) {
      retired = rc;
    }
  };
  auto detach = [&] {
    result = rocjitsu::PrivateKfdFd::close_stream(
        fd,
        [&] {
          ctx.start_stream_release(fd, serial, release);
          called = true;
          return fn(stream);
        },
        true);
    error = errno;
    if (called) {
#ifdef RJ_INTERPOSER_TEST_HOOKS
      if (serial)
        test_fd_operation(fd);
#endif
      retired = ctx.stream_closed(fd, serial, release);
    }
  };
  // Even an ordinary stream can detach a newer GPU alias during a
  // blocked libc close. Always arm cleanup before entering libc.
  auto abandon = [&] {
    release.exiting = true;
    if (called) {
      (void)ctx.stream_closed(fd, serial, release);
    }
    finish();
  };
  rocjitsu::with_exit_cleanup(abandon, [&] {
    detach();
    finish();
  });
  if (!called) {
    return result;
  }
  if (result == 0 && flush_error) {
    errno = flush_error;
    return EOF;
  }
  if (result >= 0 && retired < 0) {
    errno = -retired;
    return -1;
  }
  errno = error;
  return result;
}

extern "C" {
RJ_INTERPOSER_EXPORT int fclose(FILE *stream) {
  return close_native_stream(stream, fileno, InterposerContext::real().fclose, "fclose");
}

RJ_INTERPOSER_EXPORT int pclose(FILE *stream) {
  return close_native_stream(stream, fileno, InterposerContext::real().pclose, "pclose");
}

RJ_INTERPOSER_EXPORT int closedir(DIR *dir) {
  return close_native_stream(dir, dirfd, InterposerContext::real().closedir, "closedir");
}

RJ_INTERPOSER_EXPORT FILE *fopen(const char *path, const char *mode) {
  if (recursive_mutation()) {
    return nullptr;
  }
  if (!InterposerContext::real().ready()) {
    auto fn = util::lookup_symbol<FILE *(*)(const char *, const char *)>(RTLD_NEXT, "fopen");
    return fn ? fn(path, mode) : nullptr;
  }
  if (!rj_owns_interposer_state()) {
    int refuse_errno = 0;
    if (rj_child_must_refuse_open(AT_FDCWD, path, &refuse_errno)) {
      errno = refuse_errno;
      return nullptr;
    }
    // Call libc's fopen and POST-validate, rather than re-deriving open flags and
    // using fdopen. Re-deriving loses semantics only libc's own mode parser has: the
    // 0666 creation mode for "w"/"a", "x" (exclusive -- must fail EEXIST rather than
    // truncate), and "e" (FD_CLOEXEC). Validating the descriptor afterwards closes
    // the same path-swap window without reimplementing any of that.
    FILE *stream = InterposerContext::real().fopen(path, mode);
    if (!stream) {
      return nullptr;
    }
    struct stat st {};
    const int fd = fileno(stream);
    if (fd >= 0 && InterposerContext::real().fstat_fn &&
        rocjitsu::stat_memory_backing(fd, &st) == 0 && rj_is_gpu_device_stat(st)) {
      fclose(stream);
      errno = ENODEV;
      return nullptr;
    }
    return stream;
  }
  if (!path || !mode) {
    return nullptr;
  }

  int open_flags = InterposerContext::fopen_flags_from_mode(mode);
  if (is_proc_maps_path(path)) {
    DeferCancellation guard;
    const auto snapshot =
        publish_proc_maps_snapshot(path, open_flags, [&](int fd, ProcSnapshot &output) -> FILE * {
          if (fd < 0) {
            return nullptr;
          }
          FILE *stream = fdopen(fd, mode);
          if (stream) {
            InterposerContext::ctx.retire_close(fd);
            output.file().release();
          }
          return stream;
        });
    if (snapshot) {
      return *snapshot;
    }
  }

  const char *actual = path;
  std::string redirected;
  if (!InterposerContext::in_construction) {
    redirected = InterposerContext::ctx.redirect_sysfs_path(path);
    if (redirected.empty()) {
      redirected = redirect_sys_dev_char(path);
    }
    if (!redirected.empty()) {
      actual = redirected.c_str();
    }
  }

  // Preserve libc's creation permissions and mode extensions (x/e) after redirection.
  return InterposerContext::in_construction ? InterposerContext::real().fopen(actual, mode)
                                            : InterposerContext::ctx.open_stream(actual, mode);
}

RJ_INTERPOSER_EXPORT FILE *fopen64(const char *path, const char *mode) { return fopen(path, mode); }

RJ_INTERPOSER_EXPORT FILE *freopen(const char *path, const char *mode, FILE *stream) {
  if (recursive_mutation()) {
    return nullptr;
  }
  if (!path || !mode) {
    return nullptr;
  }
  if (InterposerContext::real().ready() && !rj_owns_interposer_state()) {
    int refuse_errno = 0;
    if (rj_child_must_refuse_open(AT_FDCWD, path, &refuse_errno)) {
      // POSIX freopen closes the original stream FIRST and does so even when opening
      // the replacement fails, so refusing must not leave the caller's descriptor
      // live -- it would otherwise outlive a failed freopen and survive the exec that
      // follows. fclose can set errno itself, so restore ours afterwards. Guarded
      // because the owner path below treats a null stream as reachable too.
      RJ_DIAGNOSTIC_PUSH
      RJ_DIAGNOSTIC_IGNORE_NONNULL_COMPARE
      if (stream) {
        fclose(stream);
      }
      RJ_DIAGNOSTIC_POP
      errno = refuse_errno;
      return nullptr;
    }
    // freopen cannot be expressed as fdopen of a pre-validated descriptor -- it must
    // rebind the caller's stream -- so validate AFTER the fact instead, closing the
    // classify/reopen window from the other side. A swapped symlink that lands a GPU
    // device here is closed before the stream is returned.
    FILE *reopened = InterposerContext::real().freopen(path, mode, stream);
    if (!reopened) {
      return nullptr;
    }
    struct stat st {};
    const int fd = fileno(reopened);
    if (fd >= 0 && InterposerContext::real().fstat_fn &&
        rocjitsu::stat_memory_backing(fd, &st) == 0 && rj_is_gpu_device_stat(st)) {
      fclose(reopened);
      errno = ENODEV;
      return nullptr;
    }
    return reopened;
  }
  RJ_DIAGNOSTIC_PUSH
  RJ_DIAGNOSTIC_IGNORE_NONNULL_COMPARE
  if (stream) {
    ::fclose(stream);
  }
  RJ_DIAGNOSTIC_POP
  return fopen(path, mode);
}

RJ_INTERPOSER_EXPORT FILE *freopen64(const char *path, const char *mode, FILE *stream) {
  return freopen(path, mode, stream);
}

// -- stat/lstat/access interposition --

static std::string redirect_sysfs_path(const char *path) {
  if (!path || !InterposerContext::real().ready() || InterposerContext::in_construction) {
    return {};
  }
  return InterposerContext::ctx.redirect_sysfs_path(path);
}

static std::string redirect_sys_dev_char(const char *path) {
  if (!path || !InterposerContext::real().ready() || InterposerContext::in_construction) {
    return {};
  }
  std::string_view sv(path);
  constexpr std::string_view prefix = "/sys/dev/char/";
  if (!sv.starts_with(prefix)) {
    return {};
  }

  auto rest = sv.substr(prefix.size());
  auto colon = rest.find(':');
  if (colon == std::string_view::npos) {
    return {};
  }

  uint32_t major_num = 0, minor_num = 0;
  if (std::from_chars(rest.data(), rest.data() + colon, major_num).ec != std::errc{} ||
      major_num != 226) {
    return {};
  }

  auto after_colon = rest.substr(colon + 1);
  auto slash_pos = after_colon.find('/');
  auto minor_end = (slash_pos != std::string_view::npos) ? after_colon.data() + slash_pos
                                                         : after_colon.data() + after_colon.size();
  if (std::from_chars(after_colon.data(), minor_end, minor_num).ec != std::errc{}) {
    return {};
  }

  std::string drm_base;
  {
    auto drv = InterposerContext::ctx.driver();
    if (drv) {
      auto direct = drv->redirect_sysfs_path(path);
      if (!direct.empty()) {
        return direct;
      }
      drm_base = drv->drm_path();
    } else {
      drm_base = InterposerContext::ctx.remote_drm_path();
    }
  }
  if (drm_base.empty()) {
    return {};
  }

  std::string entry = (minor_num >= 128) ? "renderD" + std::to_string(minor_num)
                                         : "card" + std::to_string(minor_num);
  std::string suffix;
  if (slash_pos != std::string_view::npos) {
    suffix = std::string(after_colon.substr(slash_pos));
  }

  return drm_base + "/" + entry + suffix;
}

// Return the GPU metadata BY VALUE. Returning a raw pointer into the local
// topology or the remote driver would dangle: the remote snapshot below is
// destroyed when this function returns, so a concurrent teardown could free the
// object while the caller still dereferenced the pointer. A copy is cheap and
// severs that lifetime dependency.
/// @brief GPU metadata for a DRM file, answered by ITS backend.
/// @details The file's lease is immutable for its whole life, so this cannot drift
/// onto another backend the way a global lookup can. Falls back to the global helper
/// only for a file with no lease (which cannot happen for a synthetic node, but
/// keeps this total).
static std::optional<Sysfs::GpuInfo>
interposer_gpu_info_for(const InterposerContext::DrmFileToken &file) {
  if (!file) {
    return std::nullopt;
  }
  const uint32_t render_minor = InterposerContext::ctx.drm_render_minor(file);
  const auto &lease = file->backend_lease;
  if (const auto &local = lease.local()) {
    if (const Sysfs::GpuInfo *info = local->gpu_info_for_render_minor(render_minor)) {
      return *info;
    }
    return std::nullopt;
  }
  if (const auto &remote = lease.remote()) {
    if (const Sysfs::GpuInfo *info = remote->gpu_info_for_render_minor(render_minor)) {
      return *info;
    }
    return std::nullopt;
  }
  return interposer_gpu_info(render_minor);
}

static std::optional<Sysfs::GpuInfo> interposer_gpu_info(uint32_t render_minor) {
  {
    if (auto drv = InterposerContext::ctx.driver()) {
      if (const Sysfs::GpuInfo *info = drv->gpu_info_for_render_minor(render_minor)) {
        return *info;
      }
      return std::nullopt;
    }
  }
  if (auto remote = InterposerContext::ctx.remote()) {
    if (const Sysfs::GpuInfo *info = remote->gpu_info_for_render_minor(render_minor)) {
      return *info;
    }
  }
  return std::nullopt;
}

static std::string redirect_dev_dri(const char *path) {
  if (!path || !InterposerContext::real().ready() || InterposerContext::in_construction) {
    return {};
  }
  std::string_view sv(path);
  // Redirect both the /dev/dri directory and individual node files
  // (/dev/dri/renderD<minor>, /dev/dri/card<n>) into our synthetic dev_dri
  // tree. libdrm's drmGetMinorType probes node existence with access() on these
  // exact paths to classify an fd as a render node; without per-node redirect
  // the probe hits the real host (where extra GPUs don't exist) and fails,
  // breaking amdgpu_device_initialize's amdgpu_get_auth on multi-GPU configs.
  constexpr std::string_view kDevDri = "/dev/dri/";
  bool is_dir = (sv == "/dev/dri" || sv == "/dev/dri/");
  bool is_node = sv.starts_with(kDevDri) && (sv.substr(kDevDri.size()).starts_with("renderD") ||
                                             sv.substr(kDevDri.size()).starts_with("card"));
  if (!is_dir && !is_node) {
    return {};
  }
  if (!InterposerContext::ctx.initialized()) {
    InterposerContext::ctx.get_or_create();
  }
  std::string drm_base;
  {
    auto drv = InterposerContext::ctx.driver();
    if (drv) {
      auto direct = drv->redirect_sysfs_path(path);
      if (!direct.empty()) {
        return direct;
      }
      drm_base = drv->drm_path();
    } else {
      drm_base = InterposerContext::ctx.remote_drm_path();
    }
  }
  if (drm_base.empty()) {
    return {};
  }
  if (is_dir) {
    return drm_base + "/dev_dri";
  }
  return drm_base + "/dev_dri/" + std::string(sv.substr(kDevDri.size()));
}

static int finish_drm_node_stat(const char *path, int result, mode_t *mode, dev_t *device) {
  if (result != 0 || !path || !S_ISREG(*mode)) {
    return result;
  }
  std::string_view view(path);
  if (!view.starts_with("/dev/dri/renderD") &&
      view.find("/dev_dri/renderD") == std::string_view::npos &&
      view.find("/dev_dri/card") == std::string_view::npos) {
    return result;
  }
  std::string drm_base;
  if (auto driver = InterposerContext::ctx.driver()) {
    drm_base = driver->drm_path();
  } else {
    drm_base = InterposerContext::ctx.remote_drm_path();
  }
  if (drm_base.empty()) {
    return result;
  }

  uint32_t node_minor = 0;
  bool synthetic_node = render_minor_from_drm_node_path(path, drm_base.c_str(), &node_minor) &&
                        interposer_gpu_info(node_minor).has_value();
  const std::string primary_prefix = drm_base + "/dev_dri/card";
  if (view.starts_with(primary_prefix)) {
    // The existing file belongs to the generated tree. Its primary index is
    // independent of the configured render minor (card0 may pair with renderD129).
    synthetic_node = parse_render_minor_suffix(view.data() + primary_prefix.size(),
                                               view.data() + view.size(), &node_minor);
  }
  if (synthetic_node) {
    // libdrm groups primary/render nodes using their character-device metadata.
    // Backing files are regular files, but their public identities follow DRM.
    *device = makedev(226, node_minor);
    *mode = (*mode & ~S_IFMT) | S_IFCHR;
  }
  return result;
}

RJ_INTERPOSER_EXPORT int stat(const char *path, struct stat *buf) {
  if (!InterposerContext::real().ready()) {
    auto fn = util::lookup_symbol<int (*)(const char *, struct stat *)>(RTLD_NEXT, "stat");
    return fn ? fn(path, buf) : -1;
  }
  if (locked_syscall || !rj_owns_interposer_state()) {
    return InterposerContext::real().stat(path, buf);
  }
  auto redirected = redirect_sysfs_path(path);
  if (redirected.empty()) {
    redirected = redirect_sys_dev_char(path);
  }
  if (redirected.empty()) {
    redirected = redirect_dev_dri(path);
  }
  const char *actual = redirected.empty() ? path : redirected.c_str();
  int result = InterposerContext::real().stat(actual, buf);
  return result == 0 ? finish_drm_node_stat(actual, result, &buf->st_mode, &buf->st_rdev) : result;
}

RJ_INTERPOSER_EXPORT int lstat(const char *path, struct stat *buf) {
  if (!InterposerContext::real().ready()) {
    auto fn = util::lookup_symbol<int (*)(const char *, struct stat *)>(RTLD_NEXT, "lstat");
    return fn ? fn(path, buf) : -1;
  }
  if (locked_syscall || !rj_owns_interposer_state()) {
    return InterposerContext::real().lstat(path, buf);
  }
  auto redirected = redirect_sysfs_path(path);
  if (redirected.empty()) {
    redirected = redirect_sys_dev_char(path);
  }
  if (redirected.empty()) {
    redirected = redirect_dev_dri(path);
  }
  const char *actual = redirected.empty() ? path : redirected.c_str();
  int result = InterposerContext::real().lstat(actual, buf);
  return result == 0 ? finish_drm_node_stat(actual, result, &buf->st_mode, &buf->st_rdev) : result;
}

RJ_INTERPOSER_EXPORT int access(const char *path, int mode) {
  if (!InterposerContext::real().ready()) {
    auto fn = util::lookup_symbol<int (*)(const char *, int)>(RTLD_NEXT, "access");
    return fn ? fn(path, mode) : -1;
  }
  if (locked_syscall || !rj_owns_interposer_state()) {
    return InterposerContext::real().access(path, mode);
  }
  auto redirected = redirect_sysfs_path(path);
  if (redirected.empty()) {
    redirected = redirect_sys_dev_char(path);
  }
  if (redirected.empty()) {
    redirected = redirect_dev_dri(path);
  }
  if (!redirected.empty()) {
    return InterposerContext::real().access(redirected.c_str(), mode);
  }
  return InterposerContext::real().access(path, mode);
}

// -- opendir interposition --

RJ_INTERPOSER_EXPORT DIR *opendir(const char *name) {
  if (recursive_mutation()) {
    return nullptr;
  }
  if (!InterposerContext::real().ready()) {
    auto fn = util::lookup_symbol<DIR *(*)(const char *)>(RTLD_NEXT, "opendir");
    return fn ? fn(name) : nullptr;
  }
  if (!rj_owns_interposer_state()) {
    return InterposerContext::real().opendir(name);
  }
  auto *volatile p_od = name;
  if (!p_od) {
    errno = EINVAL;
    return nullptr;
  }
  if (!InterposerContext::in_construction) {
    std::string redirected = InterposerContext::ctx.redirect_sysfs_path(name);
    if (redirected.empty()) {
      redirected = redirect_sys_dev_char(name);
    }
    if (redirected.empty()) {
      redirected = redirect_dev_dri(name);
    }
    return InterposerContext::ctx.open_directory(redirected.empty() ? name : redirected.c_str());
  }
  return InterposerContext::real().opendir(name);
}

// -- fstat interposition (DRM descriptors → synthetic device identity) --

// Keep borrowed display render descriptors in the same device namespace as
// /dev/dri and sysfs. libdrm matches fstat(fd).st_rdev against enumerated nodes;
// the host display GPU's minor need not exist in the simulated topology.
// Primary nodes retain their real identity for host display control, as do
// hardware-backed guests, which have no synthetic DRM enumeration tree.
static std::optional<dev_t> synthetic_alias_for_host_drm(dev_t device) {
  if (major(device) != 226 || minor(device) < 128 || InterposerContext::in_construction) {
    return std::nullopt;
  }
  if (!InterposerContext::ctx.initialized()) {
    InterposerContext::ctx.get_or_create();
  }
  // Card 0 uses the first published GPU. Refusal of host ioctls must
  // not depend on being able to allocate a directory descriptor.
  if (auto driver = InterposerContext::ctx.driver()) {
    const auto *sim = execution_simulator(driver.get());
    if (const auto *info = sim ? sim->gpu_info_at(0) : nullptr; info && !sim->drm_path().empty()) {
      return makedev(226, info->drm_render_minor);
    }
  } else if (auto remote = InterposerContext::ctx.remote()) {
    if (const auto *info = remote->gpu_info(); info && !remote->drm_path().empty()) {
      return makedev(226, info->drm_render_minor);
    }
  }
  return std::nullopt;
}

} // extern "C"

// An unlocked native stat can observe the old file just before dup2
// retires its last route. Retry a lookup miss if a render route vanished
// during the call. Never hold the registry lock across a filesystem stat.
template <typename Stat, typename Native>
static int render_fd_stat(int fd, Stat *buf, Native native) {
  // A handler running under the private owner locks cannot take
  // fd_mutex_: a concurrent KFD lookup can hold it waiting on us.
  if (locked_syscall) {
    return native();
  }
  const bool routed = InterposerContext::real().ready() && rj_owns_interposer_state();
  auto &ctx = InterposerContext::ctx;
  for (;;) {
    const auto before = routed ? ctx.retired_render_routes() : 0;
    const auto closing = routed && fd >= 0 ? rocjitsu::PrivateKfdFd::before_open() : 0;
    const int rc = native();
    if (rc != 0) {
      if (closing && errno == EBADF) {
        rocjitsu::PrivateKfdFd::retire_detached(fd, closing);
        errno = EBADF;
      }
      return rc;
    }
#ifdef RJ_INTERPOSER_TEST_HOOKS
    if (auto hook = std::exchange(stat_hook, nullptr)) {
      hook(fd, stat_hook_arg);
    }
#endif
    if (S_ISSOCK(buf->st_mode)) {
      // A keeper token is classified by socket name. Recheck the native
      // inode even if that lookup failed, as dup2 may have replaced it.
      const FileIdentity socket{buf->st_dev, buf->st_ino};
      struct stat backing {};
      const bool token = rocjitsu::stat_memory_backing_token(fd, &backing);
      if (native() != 0) {
        return -1;
      }
      if (!S_ISSOCK(buf->st_mode) || FileIdentity{buf->st_dev, buf->st_ino} != socket) {
        continue;
      }
      if (token) {
        buf->st_dev = backing.st_dev;
        buf->st_ino = backing.st_ino;
        buf->st_mode = backing.st_mode;
        buf->st_size = backing.st_size;
      }
    }
    if (!routed) {
      return rc;
    }
    const FileIdentity file{buf->st_dev, buf->st_ino};
    if (const auto minor = ctx.render_minor_for_stat(fd, file)) {
      buf->st_rdev = makedev(226, *minor);
      buf->st_mode = (buf->st_mode & ~S_IFMT) | S_IFCHR;
    } else if (S_ISCHR(buf->st_mode)) {
      if (auto alias = synthetic_alias_for_host_drm(buf->st_rdev)) {
        buf->st_rdev = *alias;
      }
    } else if (S_ISREG(buf->st_mode) && before != ctx.retired_render_routes()) {
      continue;
    }
    return rc;
  }
}

extern "C" {

RJ_INTERPOSER_EXPORT int fstat(int fd, struct stat *buf) {
  if (!InterposerContext::real().ready()) {
    auto fn = util::lookup_symbol<int (*)(int, struct stat *)>(RTLD_NEXT, "fstat");
    return fn ? fn(fd, buf) : -1;
  }
  return render_fd_stat(fd, buf, [&] { return InterposerContext::real().fstat_fn(fd, buf); });
}

RJ_INTERPOSER_EXPORT int fstat64(int fd, struct stat64 *buf) {
  auto &real = InterposerContext::real();
  if (!real.fstat64_fn) {
    errno = ENOSYS;
    return -1;
  }
  return render_fd_stat(fd, buf, [&] { return real.fstat64_fn(fd, buf); });
}

RJ_INTERPOSER_EXPORT int __fxstat(int ver, int fd, struct stat *buf) {
  auto &real = InterposerContext::real();
  if (!real.fxstat_fn) {
    errno = ENOSYS;
    return -1;
  }
  return render_fd_stat(fd, buf, [&] { return real.fxstat_fn(ver, fd, buf); });
}

RJ_INTERPOSER_EXPORT int __fxstat64(int ver, int fd, struct stat64 *buf) {
  auto &real = InterposerContext::real();
  if (!real.fxstat64_fn) {
    errno = ENOSYS;
    return -1;
  }
  return render_fd_stat(fd, buf, [&] { return real.fxstat64_fn(ver, fd, buf); });
}

// libc canonicalization uses internal filesystem calls that bypass the ordinary
// stat/readlink wrappers. Redirect the input before resolving symlinks so libdrm
// cannot escape from a simulated node to the host GPU's PCI sysfs directory.
static std::string redirect_canonical_path(const char *path) {
  auto redirected = redirect_sysfs_path(path);
  if (redirected.empty()) {
    redirected = redirect_sys_dev_char(path);
  }
  if (redirected.empty()) {
    redirected = redirect_dev_dri(path);
  }
  return redirected;
}

RJ_INTERPOSER_EXPORT char *realpath(const char *path, char *resolved_path) {
  auto &real = InterposerContext::real();
  if (!real.ready()) {
    auto fn = rocjitsu::resolve_host_realpath();
    return fn ? fn(path, resolved_path) : nullptr;
  }
  if (locked_syscall || !rj_owns_interposer_state() || InterposerContext::in_construction) {
    return real.realpath_fn(path, resolved_path);
  }
  auto redirected = redirect_canonical_path(path);
  return real.realpath_fn(redirected.empty() ? path : redirected.c_str(), resolved_path);
}

RJ_INTERPOSER_EXPORT char *__realpath_chk(const char *path, char *resolved_path, size_t size) {
  auto &real = InterposerContext::real();
  if (!real.ready()) {
    auto fn =
        util::lookup_symbol<char *(*)(const char *, char *, size_t)>(RTLD_NEXT, "__realpath_chk");
    return fn ? fn(path, resolved_path, size) : nullptr;
  }
  if (!real.realpath_chk_fn) {
    errno = ENOSYS;
    return nullptr;
  }
  if (locked_syscall || !rj_owns_interposer_state() || InterposerContext::in_construction) {
    return real.realpath_chk_fn(path, resolved_path, size);
  }
  auto redirected = redirect_canonical_path(path);
  return real.realpath_chk_fn(redirected.empty() ? path : redirected.c_str(), resolved_path, size);
}

// -- readlink interposition (redirect /sys/dev/char/) --

RJ_INTERPOSER_EXPORT ssize_t readlink(const char *path, char *buf, size_t bufsiz) {
  if (!InterposerContext::real().ready()) {
    auto fn = util::lookup_symbol<ssize_t (*)(const char *, char *, size_t)>(RTLD_NEXT, "readlink");
    return fn ? fn(path, buf, bufsiz) : -1;
  }
  if (locked_syscall || !rj_owns_interposer_state()) {
    return InterposerContext::real().readlink_fn(path, buf, bufsiz);
  }
  auto redirected = redirect_sys_dev_char(path);
  if (redirected.empty()) {
    redirected = redirect_sysfs_path(path);
  }
  const char *actual = redirected.empty() ? path : redirected.c_str();
  return InterposerContext::real().readlink_fn(actual, buf, bufsiz);
}

// -- stat64/lstat64 interposition (distinct from stat on glibc 2.33+) --

RJ_INTERPOSER_EXPORT int stat64(const char *path, struct stat64 *buf) {
  auto &real = InterposerContext::real();
  if (!real.stat64_fn) {
    // The alias table is resolved eagerly in init(); a call that lands before
    // that has no passthrough to use. Fail with an errno rather than -1 alone,
    // which would leave the caller reading a stale one.
    errno = ENOSYS;
    return -1;
  }
  // Gate BEFORE redirect_sysfs_path(), which reaches published driver and fd state.
  // No lazy static above this point (see LibcPassthrough for why).
  if (!real.ready() || locked_syscall || !rj_owns_interposer_state()) {
    return real.stat64_fn(path, buf);
  }
  auto redirected = redirect_sysfs_path(path);
  if (redirected.empty()) {
    redirected = redirect_sys_dev_char(path);
  }
  if (redirected.empty()) {
    redirected = redirect_dev_dri(path);
  }
  const char *actual = redirected.empty() ? path : redirected.c_str();
  int result = real.stat64_fn(actual, buf);
  return result == 0 ? finish_drm_node_stat(actual, result, &buf->st_mode, &buf->st_rdev) : result;
}

RJ_INTERPOSER_EXPORT int lstat64(const char *path, struct stat64 *buf) {
  auto &real = InterposerContext::real();
  if (!real.lstat64_fn) {
    // The alias table is resolved eagerly in init(); a call that lands before
    // that has no passthrough to use. Fail with an errno rather than -1 alone,
    // which would leave the caller reading a stale one.
    errno = ENOSYS;
    return -1;
  }
  // Gate BEFORE redirect_sysfs_path(), which reaches published driver and fd state.
  // No lazy static above this point (see LibcPassthrough for why).
  if (!real.ready() || locked_syscall || !rj_owns_interposer_state()) {
    return real.lstat64_fn(path, buf);
  }
  auto redirected = redirect_sysfs_path(path);
  if (redirected.empty()) {
    redirected = redirect_sys_dev_char(path);
  }
  if (redirected.empty()) {
    redirected = redirect_dev_dri(path);
  }
  const char *actual = redirected.empty() ? path : redirected.c_str();
  int result = real.lstat64_fn(actual, buf);
  return result == 0 ? finish_drm_node_stat(actual, result, &buf->st_mode, &buf->st_rdev) : result;
}

RJ_INTERPOSER_EXPORT int __xstat(int ver, const char *path, struct stat *buf) {
  auto &real = InterposerContext::real();
  if (!real.xstat_fn) {
    // The alias table is resolved eagerly in init(); a call that lands before
    // that has no passthrough to use. Fail with an errno rather than -1 alone,
    // which would leave the caller reading a stale one.
    errno = ENOSYS;
    return -1;
  }
  // Gate BEFORE redirect_sysfs_path(), which reaches published driver and fd state.
  // No lazy static above this point (see LibcPassthrough for why).
  if (!real.ready() || locked_syscall || !rj_owns_interposer_state()) {
    return real.xstat_fn(ver, path, buf);
  }
  auto redirected = redirect_sysfs_path(path);
  if (redirected.empty()) {
    redirected = redirect_sys_dev_char(path);
  }
  if (redirected.empty()) {
    redirected = redirect_dev_dri(path);
  }
  const char *actual = redirected.empty() ? path : redirected.c_str();
  int result = real.xstat_fn(ver, actual, buf);
  return result == 0 ? finish_drm_node_stat(actual, result, &buf->st_mode, &buf->st_rdev) : result;
}

RJ_INTERPOSER_EXPORT int __xstat64(int ver, const char *path, struct stat64 *buf) {
  auto &real = InterposerContext::real();
  if (!real.xstat64_fn) {
    // The alias table is resolved eagerly in init(); a call that lands before
    // that has no passthrough to use. Fail with an errno rather than -1 alone,
    // which would leave the caller reading a stale one.
    errno = ENOSYS;
    return -1;
  }
  // Gate BEFORE redirect_sysfs_path(), which reaches published driver and fd state.
  // No lazy static above this point (see LibcPassthrough for why).
  if (!real.ready() || locked_syscall || !rj_owns_interposer_state()) {
    return real.xstat64_fn(ver, path, buf);
  }
  auto redirected = redirect_sysfs_path(path);
  if (redirected.empty()) {
    redirected = redirect_sys_dev_char(path);
  }
  if (redirected.empty()) {
    redirected = redirect_dev_dri(path);
  }
  const char *actual = redirected.empty() ? path : redirected.c_str();
  int result = real.xstat64_fn(ver, actual, buf);
  return result == 0 ? finish_drm_node_stat(actual, result, &buf->st_mode, &buf->st_rdev) : result;
}

RJ_INTERPOSER_EXPORT int __lxstat(int ver, const char *path, struct stat *buf) {
  auto &real = InterposerContext::real();
  if (!real.lxstat_fn) {
    // The alias table is resolved eagerly in init(); a call that lands before
    // that has no passthrough to use. Fail with an errno rather than -1 alone,
    // which would leave the caller reading a stale one.
    errno = ENOSYS;
    return -1;
  }
  // Gate BEFORE redirect_sysfs_path(), which reaches published driver and fd state.
  // No lazy static above this point (see LibcPassthrough for why).
  if (!real.ready() || locked_syscall || !rj_owns_interposer_state()) {
    return real.lxstat_fn(ver, path, buf);
  }
  auto redirected = redirect_sysfs_path(path);
  if (redirected.empty()) {
    redirected = redirect_sys_dev_char(path);
  }
  if (redirected.empty()) {
    redirected = redirect_dev_dri(path);
  }
  const char *actual = redirected.empty() ? path : redirected.c_str();
  int result = real.lxstat_fn(ver, actual, buf);
  return result == 0 ? finish_drm_node_stat(actual, result, &buf->st_mode, &buf->st_rdev) : result;
}

RJ_INTERPOSER_EXPORT int __lxstat64(int ver, const char *path, struct stat64 *buf) {
  auto &real = InterposerContext::real();
  if (!real.lxstat64_fn) {
    // The alias table is resolved eagerly in init(); a call that lands before
    // that has no passthrough to use. Fail with an errno rather than -1 alone,
    // which would leave the caller reading a stale one.
    errno = ENOSYS;
    return -1;
  }
  // Gate BEFORE redirect_sysfs_path(), which reaches published driver and fd state.
  // No lazy static above this point (see LibcPassthrough for why).
  if (!real.ready() || locked_syscall || !rj_owns_interposer_state()) {
    return real.lxstat64_fn(ver, path, buf);
  }
  auto redirected = redirect_sysfs_path(path);
  if (redirected.empty()) {
    redirected = redirect_sys_dev_char(path);
  }
  if (redirected.empty()) {
    redirected = redirect_dev_dri(path);
  }
  const char *actual = redirected.empty() ? path : redirected.c_str();
  int result = real.lxstat64_fn(ver, actual, buf);
  return result == 0 ? finish_drm_node_stat(actual, result, &buf->st_mode, &buf->st_rdev) : result;
}

// fork() is not interposed. The child handler resets only an unused context;
// after backend initialization the owner-PID gate still requires exec. The gate
// also covers primitives that do not run handlers, including vfork/posix_spawn.

} // extern "C"

// HSA signal wait overrides (sleeping host waits).
//
// HIP's default active wait reaches ROCr through these exported entry points
// (libamdhip64 imports them from libhsa-runtime64 through the PLT), and for the
// GPU-only signals it creates ROCr spins in user space without a syscall. With
// the simulator in-process that spin costs a host core for the whole simulated
// kernel. While a local SimulatedKfd is active, RJ_HOST_SIGNAL_WAIT is not
// "spin" and the loaded runtime is known to have ROCr's watchdog disabled,
// sleep on the notifier the simulated KFD bumps on every simulated completion
// instead; otherwise forward to ROCr unchanged. ROCr reads
// HSA_SIGNAL_WAIT_ABORT_TIMEOUT each time hsa_init() loads the runtime. This
// library exports HSA_AMD_TOOL_PRIORITY, so ROCr finds it among the loaded
// libraries and calls its OnLoad and OnUnload tool callbacks for every load,
// however the client reaches ROCr; the callbacks track the setting of the
// current load. ROCr's internal waits (async handler, internal blit copies)
// call its own C++ methods directly and keep ROCr's own wait, as do
// hsa_amd_signal_wait_any and hsa_amd_signal_wait_all, which are not
// overridden.

/// ROCr's API table, which ROCr passes to tool callbacks (hsa_api_trace.h).
struct HsaApiTable;

namespace {

/// @brief ROCr's real entry points behind the HSA overrides.
struct RocrSignalEntryPoints {
  rocjitsu::HsaSignalEntryPoints signal;
  hsa_status_t (*system_get_info)(hsa_system_info_t, void *) = nullptr;
};

/// @brief The watchdog setting of the loaded runtime, when known.
/// @details Constant-initialized and trivially destructible, so ROCr's tool
/// callbacks and waits may use it before main() and during exit.
rocjitsu::RocrWatchdogSetting rocr_watchdog;
static_assert(std::is_trivially_destructible_v<rocjitsu::RocrWatchdogSetting>);

/// @brief Resolve one required ROCr symbol or terminate with a diagnostic.
/// @details Reaching an HSA wait override means the caller linked ROCr, so a
/// missing definition, behind this library or in the loaded ROCr, is a broken
/// process image.
template <typename Fn> Fn require_rocr_symbol(const char *name) {
  void *symbol = rocjitsu::find_hidden_symbol(name, rocjitsu::kHsaRuntimeLibrary);
  if (symbol == nullptr) {
    util::Logger::warn("rocjitsu: HSA wait interposition cannot resolve ROCr's ", name);
    std::abort();
  }
  return reinterpret_cast<Fn>(symbol);
}

const RocrSignalEntryPoints &rocr_signal_entry_points() {
  static const RocrSignalEntryPoints points = [] {
    using Wait = rocjitsu::HsaSignalEntryPoints::Wait;
    using Load = rocjitsu::HsaSignalEntryPoints::Load;
    RocrSignalEntryPoints entry_points;
    entry_points.signal.wait_scacquire = require_rocr_symbol<Wait>("hsa_signal_wait_scacquire");
    entry_points.signal.wait_relaxed = require_rocr_symbol<Wait>("hsa_signal_wait_relaxed");
    entry_points.signal.load_scacquire = require_rocr_symbol<Load>("hsa_signal_load_scacquire");
    entry_points.signal.load_relaxed = require_rocr_symbol<Load>("hsa_signal_load_relaxed");
    entry_points.system_get_info =
        require_rocr_symbol<decltype(entry_points.system_get_info)>("hsa_system_get_info");
    return entry_points;
  }();
  return points;
}

/// @brief The RJ_HOST_SIGNAL_WAIT mode, read once; an invalid value terminates.
rocjitsu::HostSignalWaitMode host_signal_wait_mode() {
  static const rocjitsu::HostSignalWaitMode mode = [] {
    util::StringDiagnostic diagnostic;
    util::FailureOr<rocjitsu::HostSignalWaitMode> parsed =
        rocjitsu::host_signal_wait_mode_from_value(std::getenv(rocjitsu::kHostSignalWaitEnv),
                                                   diagnostic.emitter());
    if (parsed.failed()) {
      util::Logger::warn("rocjitsu: ", diagnostic.message());
      std::abort();
    }
    return parsed.value();
  }();
  return mode;
}

/// @brief HSA system timestamp frequency, or zero if ROCr cannot report it.
uint64_t hsa_timestamp_frequency(const RocrSignalEntryPoints &rocr) {
  static std::atomic<uint64_t> cached{0};
  uint64_t frequency = cached.load(std::memory_order_relaxed);
  if (frequency != 0) {
    return frequency;
  }
  if (rocr.system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &frequency) != HSA_STATUS_SUCCESS) {
    return 0;
  }
  cached.store(frequency, std::memory_order_relaxed);
  return frequency;
}

/// @brief True when HSA signal waits should sleep on the simulated-completion notifier.
bool sleeping_host_signal_wait_applies() {
  // Only ROCr's own wait checks its watchdog, so a sleeping wait would let a
  // stalled dispatch hang past the abort timeout the client asked for. Waits
  // forward unless the loaded runtime is known to have it disabled.
  if (!rocjitsu::host_signal_waits_may_sleep(host_signal_wait_mode(), rocr_watchdog)) {
    return false;
  }
  // Remote (daemon) and guest drivers complete signals in another process and
  // never bump this process's notifier; they keep ROCr's own wait.
  return InterposerContext::real().ready() && rj_owns_interposer_state() &&
         InterposerContext::ctx.driver_is_simulated();
}

/// @brief Shared body of the HSA signal wait overrides.
hsa_signal_value_t interposed_hsa_signal_wait(rocjitsu::HsaSignalWaitOrder order,
                                              hsa_signal_t signal, hsa_signal_condition_t condition,
                                              hsa_signal_value_t compare_value,
                                              uint64_t timeout_hint,
                                              hsa_wait_state_t wait_state_hint) {
  const RocrSignalEntryPoints &rocr = rocr_signal_entry_points();
  rocjitsu::HsaSignalWaitSettings settings;
  settings.sleep = sleeping_host_signal_wait_applies();
  if (settings.sleep) {
    settings.notifier = &rocjitsu::HostSignalWaitNotifier::instance();
    settings.timestamp_frequency = hsa_timestamp_frequency(rocr);
  }
  // A sleeping wait never calls ROCr's wait and samples the signal through
  // ROCr's exported loads, so a tracer that wraps ROCr's API table, such as
  // ROCTracer, records one load per sample and no wait. RJ_HOST_SIGNAL_WAIT=spin
  // forwards every wait, which keeps it traced.
  return rocjitsu::wait_hsa_signal(rocr.signal, settings, order, signal, condition, compare_value,
                                   timeout_hint, wait_state_hint);
}

} // namespace

extern "C" {

// ROCr tool interface. ROCr calls OnLoad of every loaded library that exports
// HSA_AMD_TOOL_PRIORITY while it loads the runtime, and OnUnload when the last
// reference is released, both under its own lock. The callbacks leave the API
// table unchanged, so the priority, which orders the tools that change it,
// does not matter.
RJ_INTERPOSER_EXPORT extern const uint32_t HSA_AMD_TOOL_PRIORITY = 0;

RJ_INTERPOSER_EXPORT bool OnLoad(HsaApiTable * /*table*/, uint64_t /*runtime_version*/,
                                 uint64_t /*failed_tool_count*/,
                                 const char *const * /*failed_tool_names*/) {
  rocr_watchdog.record_load();
  return true;
}

RJ_INTERPOSER_EXPORT void OnUnload() { rocr_watchdog.record_unload(); }

RJ_INTERPOSER_EXPORT hsa_signal_value_t hsa_signal_wait_scacquire(
    hsa_signal_t signal, hsa_signal_condition_t condition, hsa_signal_value_t compare_value,
    uint64_t timeout_hint, hsa_wait_state_t wait_state_hint) {
  return interposed_hsa_signal_wait(rocjitsu::HsaSignalWaitOrder::Acquire, signal, condition,
                                    compare_value, timeout_hint, wait_state_hint);
}

// Deprecated alias of hsa_signal_wait_scacquire; ROCr exports both names for
// the same function, so a caller bound to the old name must not bypass the
// override.
RJ_INTERPOSER_EXPORT hsa_signal_value_t hsa_signal_wait_acquire(hsa_signal_t signal,
                                                                hsa_signal_condition_t condition,
                                                                hsa_signal_value_t compare_value,
                                                                uint64_t timeout_hint,
                                                                hsa_wait_state_t wait_state_hint) {
  return interposed_hsa_signal_wait(rocjitsu::HsaSignalWaitOrder::Acquire, signal, condition,
                                    compare_value, timeout_hint, wait_state_hint);
}

RJ_INTERPOSER_EXPORT hsa_signal_value_t hsa_signal_wait_relaxed(hsa_signal_t signal,
                                                                hsa_signal_condition_t condition,
                                                                hsa_signal_value_t compare_value,
                                                                uint64_t timeout_hint,
                                                                hsa_wait_state_t wait_state_hint) {
  return interposed_hsa_signal_wait(rocjitsu::HsaSignalWaitOrder::Relaxed, signal, condition,
                                    compare_value, timeout_hint, wait_state_hint);
}

} // extern "C"
