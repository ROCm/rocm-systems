// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/kmd/linux/host_process.h"

#include <cassert>
#include <cerrno>
#include <charconv>
#include <csignal>
#include <string>
#include <string_view>
#include <utility>

#if defined(__SANITIZE_ADDRESS__)
#define RJ_CLONE_WITH_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define RJ_CLONE_WITH_ASAN 1
#endif
#endif

#if defined(RJ_CLONE_WITH_ASAN)
#include <sanitizer/common_interface_defs.h>
#endif

namespace rocjitsu {
namespace {

// Accept a single ID. Multiple NStgid values mean the mounted procfs and
// the caller use different PID namespaces, so numeric lookups are ambiguous.
int proc_status_id(const PrivateKfdFd *directory, const char *path, std::string_view key) {
  ScopedCancellationDisable guard;
  const auto &host = libc_passthrough();
  PrivateKfdFd fd(PrivateKfdFd::Mode::Busy);
  fd.ensure([&] {
    return host_call(host.openat, ::openat, directory ? directory->get() : AT_FDCWD, path,
                     O_RDONLY | O_CLOEXEC, 0);
  });
  if (!fd) {
    return -errno;
  }
  std::string status;
  char buffer[4096];
  for (;;) {
    const ssize_t count = host_call(host.read, ::read, fd.get(), buffer, sizeof(buffer));
    if (count == 0) {
      break;
    }
    if (count < 0) {
      if (errno == EINTR) {
        continue;
      }
      return -errno;
    }
    status.append(buffer, static_cast<size_t>(count));
  }
  std::string_view lines(status);
  while (!lines.empty()) {
    const size_t end = lines.find('\n');
    const auto line = lines.substr(0, end);
    if (line.starts_with(key)) {
      const size_t first = line.find_first_not_of(" \t", key.size());
      if (first == std::string_view::npos) {
        return -EIO;
      }
      pid_t id;
      const char *last = line.data() + line.size();
      const auto [next, error] = std::from_chars(line.data() + first, last, id);
      if (error != std::errc{} || id < 0) {
        return -EIO;
      }
      return next == last ? id : -EXDEV;
    }
    if (end == std::string_view::npos) {
      break;
    }
    lines.remove_prefix(end + 1);
  }
  return -ENODATA;
}

} // namespace

int proc_tracer_pid(const PrivateKfdFd &directory) {
  return proc_status_id(&directory, "status", "TracerPid:");
}

int HostProcessMonitor::pin(pid_t pid, PrivateKfdFd *directory) {
  if (pid <= 0) {
    return -ESRCH;
  }
  ScopedCancellationDisable guard;
  HostProcessMonitor candidate;
  candidate.descriptor_.ensure([&] { return host_pidfd_open(pid, 0); });
  if (!candidate.descriptor_ && errno != ENOSYS) {
    return -errno;
  }

  const auto &host = libc_passthrough();
  PrivateKfdFd proc(PrivateKfdFd::Mode::Busy);
  if (directory || !candidate.descriptor_) {
    const pid_t self = getpid();
    if (pid != self) {
      if (!candidate.descriptor_ && ::kill(pid, 0) < 0 && errno == ESRCH) {
        return -ESRCH;
      }
      const int visible = proc_status_id(nullptr, "/proc/self/status", "NStgid:");
      // Kernels built without PID namespaces omit NStgid.
      if (visible != self && visible != -ENODATA) {
        return visible < 0 ? visible : -EXDEV;
      }
    }
    const std::string path = pid == self ? "/proc/self" : "/proc/" + std::to_string(pid);
    proc.ensure([&] {
      return host_call(host.openat, ::openat, AT_FDCWD, path.c_str(),
                       O_RDONLY | O_DIRECTORY | O_CLOEXEC, 0);
    });
    if (!proc) {
      const int error = errno;
      if (candidate.descriptor_) {
        const int exited = candidate.is_exited();
        return exited == 1 ? -ESRCH : (exited < 0 ? exited : -error);
      }
      // A hidden procfs entry alone does not establish process exit.
      return error == ENOENT && ::kill(pid, 0) < 0 && errno == ESRCH ? -ESRCH : -error;
    }
    if (!candidate.descriptor_) {
      if (pid != self) {
        // A numeric procfs lookup also accepts individual thread IDs.
        const int group = proc_status_id(&proc, "status", "Tgid:");
        if (group != pid) {
          return group < 0 && group != -ENOENT ? group : -ESRCH;
        }
      }
      // Open stat relative to the same directory used for later status
      // checks. Never reopen a numeric PID after the identity is pinned.
      candidate.descriptor_.ensure([&] {
        return host_call(host.openat, ::openat, proc.get(), "stat", O_RDONLY | O_CLOEXEC, 0);
      });
      if (!candidate.descriptor_) {
        return errno == ENOENT ? -ESRCH : -errno;
      }
      candidate.proc_stat_ = true;
    }
  }
  const int exited = candidate.is_exited();
  if (exited != 0) {
    return exited == 1 ? -ESRCH : exited;
  }
  if (directory) {
    *directory = std::move(proc);
  }
  *this = std::move(candidate);
  return 0;
}

int HostProcessMonitor::is_exited() const {
  if (!descriptor_) {
    return -EBADF;
  }
  ScopedCancellationDisable guard;
  if (proc_stat_) {
    return PrivateKfdFd::capture_table([&] { return proc_stat_is_exited(descriptor_.get()); });
  }
  const int events = descriptor_.poll_now(POLLIN);
  if (events < 0) {
    return events;
  }
  if (events & (POLLERR | POLLNVAL)) {
    return -EBADF;
  }
  return (events & (POLLIN | POLLHUP)) != 0;
}

pid_t clone_host_process(int (*entry)(void *), void *stack, int flags, void *argument, int *pidfd) {
  assert((flags & CLONE_VM) == 0);
  struct Child {
    int (*entry)(void *);
    void *argument;
  } child{entry, argument};
  const auto start = +[](void *context) {
#if defined(RJ_CLONE_WITH_ASAN)
    __sanitizer_finish_switch_fiber(nullptr, nullptr, nullptr);
#endif
    const auto &copy = *static_cast<Child *>(context);
    return copy.entry(copy.argument);
  };
#if defined(RJ_CLONE_WITH_ASAN)
  // clone copies ASan's thread state but changes the child's stack. Each child
  // completes this switch at entry; the parent cancels its copy of the switch.
  void *fake_stack = nullptr;
  __sanitizer_start_switch_fiber(&fake_stack, stack, kHostChildStackSize);
#endif
  const pid_t pid = host_call(libc_passthrough().clone, ::clone, start,
                              static_cast<char *>(stack) + kHostChildStackSize, flags, &child,
                              pidfd, nullptr, nullptr);
  const int error = errno;
#if defined(RJ_CLONE_WITH_ASAN)
  const void *original_stack = nullptr;
  size_t original_size = 0;
  __sanitizer_finish_switch_fiber(nullptr, &original_stack, &original_size);
  __sanitizer_start_switch_fiber(nullptr, original_stack, original_size);
  __sanitizer_finish_switch_fiber(fake_stack, nullptr, nullptr);
#endif
  errno = error;
  return pid;
}

} // namespace rocjitsu
