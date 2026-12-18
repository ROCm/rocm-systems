// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file libc_passthrough.cpp
/// @brief dlsym(RTLD_NEXT) libc pass-through table.

#include "rocjitsu/kmd/linux/libc_passthrough.h"

#include "util/dynamic_loader.h"

#include <cassert>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <dlfcn.h>
#include <sys/mman.h>

namespace rocjitsu {

auto resolve_host_realpath() -> decltype(LibcPassthrough::realpath_fn) {
#if defined(__GLIBC__)
  // On older glibc, unversioned RTLD_NEXT can return the compatibility ABI
  // that rejects a null output buffer. Newer architectures have a later base
  // version and only one realpath implementation.
  if (auto *symbol = dlvsym(RTLD_NEXT, "realpath", "GLIBC_2.3")) {
    return reinterpret_cast<decltype(LibcPassthrough::realpath_fn)>(symbol);
  }
#endif
  return util::lookup_symbol<decltype(LibcPassthrough::realpath_fn)>(RTLD_NEXT, "realpath");
}

void LibcPassthrough::resolve() {
  std::call_once(initialization_once_, &LibcPassthrough::resolve_once, this);
}

void LibcPassthrough::resolve_once() {
  auto *handle = RTLD_NEXT;
  openat = util::lookup_symbol<decltype(openat)>(handle, "openat");
  close = util::lookup_symbol<decltype(close)>(handle, "close");
  read = util::lookup_symbol<decltype(read)>(handle, "read");
  write = util::lookup_symbol<decltype(write)>(handle, "write");
  ioctl = util::lookup_symbol<decltype(ioctl)>(handle, "ioctl");
  mmap = util::lookup_symbol<decltype(mmap)>(handle, "mmap");
  munmap = util::lookup_symbol<decltype(munmap)>(handle, "munmap");
  mremap = util::lookup_symbol<decltype(mremap)>(handle, "mremap");
  mprotect = util::lookup_symbol<decltype(mprotect)>(handle, "mprotect");
  madvise = util::lookup_symbol<decltype(madvise)>(handle, "madvise");
  memfd_create = util::lookup_symbol<decltype(memfd_create)>(handle, "memfd_create");
  dup = util::lookup_symbol<decltype(dup)>(handle, "dup");
  dup2 = util::lookup_symbol<decltype(dup2)>(handle, "dup2");
  dup3 = util::lookup_symbol<decltype(dup3)>(handle, "dup3");
  fcntl = util::lookup_symbol<decltype(fcntl)>(handle, "fcntl");
  fopen = util::lookup_symbol<decltype(fopen)>(handle, "fopen");
  fclose = util::lookup_symbol<decltype(fclose)>(handle, "fclose");
  pclose = util::lookup_symbol<decltype(pclose)>(handle, "pclose");
  freopen = util::lookup_symbol<decltype(freopen)>(handle, "freopen");
  opendir = util::lookup_symbol<decltype(opendir)>(handle, "opendir");
  readdir = util::lookup_symbol<decltype(readdir)>(handle, "readdir");
  closedir = util::lookup_symbol<decltype(closedir)>(handle, "closedir");
  stat = util::lookup_symbol<decltype(stat)>(handle, "stat");
  lstat = util::lookup_symbol<decltype(lstat)>(handle, "lstat");
  access = util::lookup_symbol<decltype(access)>(handle, "access");
  lseek_fn = util::lookup_symbol<decltype(lseek_fn)>(handle, "lseek");
  lseek64_fn = util::lookup_symbol<decltype(lseek64_fn)>(handle, "lseek64");
  fstat_fn = util::lookup_symbol<decltype(fstat_fn)>(handle, "fstat");
  // Legacy aliases, resolved eagerly so no wrapper needs a lazy static (see the
  // declarations for why that matters across fork).
  fstat64_fn = util::lookup_symbol<decltype(fstat64_fn)>(handle, "fstat64");
  fxstat_fn = util::lookup_symbol<decltype(fxstat_fn)>(handle, "__fxstat");
  fxstat64_fn = util::lookup_symbol<decltype(fxstat64_fn)>(handle, "__fxstat64");
  stat64_fn = util::lookup_symbol<decltype(stat64_fn)>(handle, "stat64");
  lstat64_fn = util::lookup_symbol<decltype(lstat64_fn)>(handle, "lstat64");
  xstat_fn = util::lookup_symbol<decltype(xstat_fn)>(handle, "__xstat");
  xstat64_fn = util::lookup_symbol<decltype(xstat64_fn)>(handle, "__xstat64");
  lxstat_fn = util::lookup_symbol<decltype(lxstat_fn)>(handle, "__lxstat");
  lxstat64_fn = util::lookup_symbol<decltype(lxstat64_fn)>(handle, "__lxstat64");
  // Before glibc 2.33, the public stat functions were header wrappers around
  // these versioned entry points, not exported symbols. Use the libc ABI (not
  // the kernel stat layout), and keep calling RTLD_NEXT to avoid our interposer.
#if defined(_STAT_VER)
  constexpr int stat_version = _STAT_VER;
#elif defined(__x86_64__)
  constexpr int stat_version = 1;
#elif defined(__aarch64__)
  constexpr int stat_version = 0;
#endif
#if defined(_STAT_VER) || defined(__x86_64__) || defined(__aarch64__)
  if (!stat && xstat_fn) {
    stat = [](const char *path, struct stat *buf) {
      return libc_passthrough().xstat_fn(stat_version, path, buf);
    };
  }
  if (!lstat && lxstat_fn) {
    lstat = [](const char *path, struct stat *buf) {
      return libc_passthrough().lxstat_fn(stat_version, path, buf);
    };
  }
  if (!fstat_fn && fxstat_fn) {
    fstat_fn = [](int fd, struct stat *buf) {
      return libc_passthrough().fxstat_fn(stat_version, fd, buf);
    };
  }
  if (!stat64_fn && xstat64_fn) {
    stat64_fn = [](const char *path, struct stat64 *buf) {
      return libc_passthrough().xstat64_fn(stat_version, path, buf);
    };
  }
  if (!lstat64_fn && lxstat64_fn) {
    lstat64_fn = [](const char *path, struct stat64 *buf) {
      return libc_passthrough().lxstat64_fn(stat_version, path, buf);
    };
  }
  if (!fstat64_fn && fxstat64_fn) {
    fstat64_fn = [](int fd, struct stat64 *buf) {
      return libc_passthrough().fxstat64_fn(stat_version, fd, buf);
    };
  }
#endif
  readlink_fn = util::lookup_symbol<decltype(readlink_fn)>(handle, "readlink");
  realpath_fn = resolve_host_realpath();
  realpath_chk_fn = util::lookup_symbol<decltype(realpath_chk_fn)>(handle, "__realpath_chk");
  fork = util::lookup_symbol<decltype(fork)>(handle, "fork");
  getsockname = util::lookup_symbol<decltype(getsockname)>(handle, "getsockname");
  sendmsg = util::lookup_symbol<decltype(sendmsg)>(handle, "sendmsg");
  recvmsg = util::lookup_symbol<decltype(recvmsg)>(handle, "recvmsg");
  recvmmsg = util::lookup_symbol<decltype(recvmmsg)>(handle, "recvmmsg");
  shmget = util::lookup_symbol<decltype(shmget)>(handle, "shmget");
  shmat = util::lookup_symbol<decltype(shmat)>(handle, "shmat");
  shmdt = util::lookup_symbol<decltype(shmdt)>(handle, "shmdt");
  shmctl = util::lookup_symbol<decltype(shmctl)>(handle, "shmctl");
  getrandom = util::lookup_symbol<decltype(getrandom)>(handle, "getrandom");
  prlimit = util::lookup_symbol<decltype(prlimit)>(handle, "prlimit");
  ftruncate = util::lookup_symbol<decltype(ftruncate)>(handle, "ftruncate");
  fallocate = util::lookup_symbol<decltype(fallocate)>(handle, "fallocate");
  socketpair = util::lookup_symbol<decltype(socketpair)>(handle, "socketpair");
  bind = util::lookup_symbol<decltype(bind)>(handle, "bind");
  epoll_ctl = util::lookup_symbol<decltype(epoll_ctl)>(handle, "epoll_ctl");
  prctl = util::lookup_symbol<decltype(prctl)>(handle, "prctl");
  epoll_create1 = util::lookup_symbol<decltype(epoll_create1)>(handle, "epoll_create1");
  eventfd = util::lookup_symbol<decltype(eventfd)>(handle, "eventfd");
  epoll_wait = util::lookup_symbol<decltype(epoll_wait)>(handle, "epoll_wait");
  accept4 = util::lookup_symbol<decltype(accept4)>(handle, "accept4");
  getsockopt = util::lookup_symbol<decltype(getsockopt)>(handle, "getsockopt");
  setsockopt = util::lookup_symbol<decltype(setsockopt)>(handle, "setsockopt");
  socket = util::lookup_symbol<decltype(socket)>(handle, "socket");
  connect = util::lookup_symbol<decltype(connect)>(handle, "connect");
  listen = util::lookup_symbol<decltype(listen)>(handle, "listen");
  execve = util::lookup_symbol<decltype(execve)>(handle, "execve");
  setsid = util::lookup_symbol<decltype(setsid)>(handle, "setsid");
  waitpid = util::lookup_symbol<decltype(waitpid)>(handle, "waitpid");
  poll = util::lookup_symbol<decltype(poll)>(handle, "poll");
  clone = util::lookup_symbol<decltype(clone)>(handle, "clone");
  exit_immediately = util::lookup_symbol<decltype(exit_immediately)>(handle, "_exit");
  // These interfaces postdate libc versions used by supported build hosts.
  pidfd_open = util::lookup_symbol<decltype(pidfd_open)>(handle, "pidfd_open");
  close_range = util::lookup_symbol<decltype(close_range)>(handle, "close_range");
  getdents64 = util::lookup_symbol<decltype(getdents64)>(handle, "getdents64");
  sem_clockwait = util::lookup_symbol<decltype(sem_clockwait)>(handle, "sem_clockwait");
  // Resolve the child scanner in the parent. RTLD_NEXT can name another
  // preload with an initialized function pointer but an inherited locked mutex.
  if (void *libc = dlopen("libc.so.6", RTLD_NOLOAD | RTLD_NOW)) {
    fork_scan.openat = util::lookup_symbol<decltype(fork_scan.openat)>(libc, "openat");
    fork_scan.close = util::lookup_symbol<decltype(fork_scan.close)>(libc, "close");
    fork_scan.getdents64 = util::lookup_symbol<decltype(getdents64)>(libc, "getdents64");
    fork_scan.getdirentries64 =
        util::lookup_symbol<decltype(fork_scan.getdirentries64)>(libc, "getdirentries64");
    fork_fstat = util::lookup_symbol<decltype(fork_fstat)>(libc, "fstat");
#if defined(_STAT_VER) || defined(__x86_64__) || defined(__aarch64__)
    if (!fork_fstat) {
      fork_fxstat = util::lookup_symbol<decltype(fork_fxstat)>(libc, "__fxstat");
      if (fork_fxstat) {
        fork_fstat = [](int fd, struct stat *buf) {
          return libc_passthrough().fork_fxstat(stat_version, fd, buf);
        };
      }
    }
#endif
    dlclose(libc);
  }
  // Keep ready() false unless every required interposed libc entry point was
  // resolved. In release builds the asserts disappear, so the boolean must not
  // claim readiness while any later call would dereference a null function
  // pointer.
  const bool initialized =
      openat && close && read && write && ioctl && mmap && munmap && mremap && mprotect &&
      madvise && memfd_create && dup && dup2 && dup3 && fcntl && fopen && freopen && opendir &&
      readdir && closedir && stat && lstat && access && fstat_fn && readlink_fn && realpath_fn &&
      fork && getsockname && sendmsg && recvmsg && shmget && shmat && shmdt && shmctl &&
      getrandom && prlimit && ftruncate && fallocate && socketpair && bind && epoll_ctl && prctl &&
      epoll_create1 && eventfd && epoll_wait && accept4 && getsockopt && setsockopt && socket &&
      connect && listen && execve && setsid && waitpid && poll && clone && exit_immediately;
  initialized_.store(initialized, std::memory_order_release);
  assert(initialized);
}

LibcPassthrough &libc_passthrough() {
  static LibcPassthrough real;
  return real;
}

int create_scratch_fd(const char *name) {
  const auto &host = libc_passthrough();
  const int fd = host_call(host.memfd_create, ::memfd_create, name, MFD_CLOEXEC);
  if (fd >= 0 || errno != ENOSYS) {
    return fd;
  }
  // Lease files, DRM handles and proc snapshots only need a private regular
  // file. O_EXCL prevents even a holder from linking the unnamed inode.
  const int scratch = host_call(host.openat, ::openat, AT_FDCWD, "/dev/shm",
                                O_TMPFILE | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
  // The owner reopens the lease through /proc/self/fd. Restore owner access
  // even if the application masks it during creation.
  if (scratch >= 0 && fchmod(scratch, 0600) < 0) {
    const int error = errno;
    host_close_fd(scratch);
    errno = error;
    return -1;
  }
  return scratch;
}

bool visit_open_descriptors(bool (*visit)(int)) {
  const auto &host = libc_passthrough();
  const DescriptorScan scan{host.openat ? host.openat : ::openat, host.close ? host.close : ::close,
                            host.getdents64, ::getdirentries64};
  return scan.visit(visit);
}

bool DescriptorScan::visit(bool (*visitor)(int)) const {
  if (!openat || !close || (!getdents64 && !getdirentries64)) {
    return false;
  }
  ScopedCancellationDisable guard;
  const int directory = openat(AT_FDCWD, "/proc/self/fd", O_RDONLY | O_DIRECTORY | O_CLOEXEC, 0);
  if (directory < 0) {
    return false;
  }
  // Directory streams allocate and can encounter locks held at fork. Both
  // libc interfaces return dirent64 records in caller-owned storage.
  const bool complete = [&] {
    alignas(dirent64) char buffer[4096];
    off64_t base = 0;
    for (;;) {
      const ssize_t count = getdents64 ? getdents64(directory, buffer, sizeof(buffer))
                                       : getdirentries64(directory, buffer, sizeof(buffer), &base);
      if (count < 0 && errno == EINTR) {
        continue;
      }
      if (count <= 0) {
        return count == 0;
      }
      size_t remaining = static_cast<size_t>(count);
      const char *entry = buffer;
      while (remaining > 0) {
        constexpr size_t kNameOffset = offsetof(dirent64, d_name);
        if (remaining <= kNameOffset || remaining > sizeof(buffer)) {
          errno = EIO;
          return false;
        }
        decltype(dirent64::d_reclen) length;
        std::memcpy(&length, entry + offsetof(dirent64, d_reclen), sizeof(length));
        if (length <= kNameOffset || length > remaining) {
          errno = EIO;
          return false;
        }
        const char *name = entry + kNameOffset;
        entry += length;
        remaining -= length;
        if (*name == '.') {
          continue;
        }
        int fd;
        const auto result = std::from_chars(name, entry, fd);
        if (result.ec != std::errc{} || result.ptr == entry || *result.ptr != '\0' || fd < 0) {
          errno = EIO;
          return false;
        }
        if (fd != directory && !visitor(fd)) {
          return false;
        }
      }
    }
  }();
  const int saved_errno = errno;
  close(directory);
  errno = saved_errno;
  return complete;
}

} // namespace rocjitsu
