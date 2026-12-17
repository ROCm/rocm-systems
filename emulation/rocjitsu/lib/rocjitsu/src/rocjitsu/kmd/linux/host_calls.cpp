// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file host_calls.cpp
/// @brief Host calls shared by the interposer and standalone memory keeper.

#include "rocjitsu/kmd/linux/libc_passthrough.h"
#include "util/dynamic_loader.h"

#include <cerrno>
#include <cstring>

namespace rocjitsu {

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
  auto open_process = host.pidfd_open;
  if (!open_process && !host.ready()) {
    // The standalone keeper runs after exec without an interposer table.
    open_process = util::lookup_symbol<decltype(open_process)>(RTLD_NEXT, "pidfd_open");
  }
  if (!open_process) {
    errno = ENOSYS;
    return -1;
  }
  return open_process(pid, flags);
}

} // namespace rocjitsu
