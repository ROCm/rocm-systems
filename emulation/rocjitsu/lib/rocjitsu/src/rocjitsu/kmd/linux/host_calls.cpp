// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file host_calls.cpp
/// @brief Host calls shared by the interposer and standalone memory keeper.

#include "rocjitsu/kmd/linux/libc_passthrough.h"
#include "rocjitsu/kmd/linux/syscall_compat.h"

#include <cerrno>
#include <cstring>
#include <sys/mman.h>

namespace rocjitsu {

int create_scratch_fd(const char *name, bool *discarded) {
  if (discarded) {
    *discarded = false;
  }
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
    if (discarded) {
      *discarded = true;
    }
    host_close_fd(scratch);
    errno = error;
    return -1;
  }
  return scratch;
}

int proc_stat_is_exited(int stat_fd) {
  char buffer[4096];
  ssize_t bytes;
  do {
    bytes = pread(stat_fd, buffer, sizeof(buffer) - 1, 0);
  } while (bytes < 0 && errno == EINTR);
  if (bytes < 0) {
    return errno == ESRCH ? 1 : -errno;
  }
  buffer[bytes] = '\0';
  // comm may itself contain spaces and parentheses. The state follows the final ')'.
  const char *name_end = std::strrchr(buffer, ')');
  if (name_end == nullptr || name_end[1] != ' ' || name_end[2] == '\0') {
    return -EIO;
  }
  if (name_end[2] != 'Z' && name_end[2] != 'X') {
    return 0;
  }
  // A thread-group leader can exit before its workers. Field 20 counts all
  // threads, including the leader until it can be reaped.
  const char *field = name_end + 2;
  for (int number = 3; number < 20; ++number) {
    field = std::strchr(field, ' ');
    if (!field) {
      return -EIO;
    }
    ++field;
  }
  return field[0] == '1' && field[1] == ' ';
}

int host_pidfd_open(pid_t pid, unsigned int flags) {
  const auto &host = libc_passthrough();
  if (host.pidfd_open) {
    return host.pidfd_open(pid, flags);
  }
  auto call = host.syscall ? host.syscall : ::syscall;
  return call(SYS_pidfd_open, static_cast<long>(pid), static_cast<unsigned long>(flags));
}

} // namespace rocjitsu
