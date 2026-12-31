// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "test_seccomp_utils.h"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <exception>
#include <iostream>
#include <iterator>
#include <vector>

namespace amd::smi::testing {

bool SetSeccompFilter(sock_filter* filter, size_t size) {
  if (kAuditArch == 0) {
    return false;
  }
  sock_fprog program{static_cast<unsigned short>(size), filter};
  return prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0 &&
         prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program) == 0;
}

bool RefuseStatCalls(int err, Refused refused) {
  // Allow every call of this architecture but statx() and, unless its flags
  // (the low word of its fourth argument) hold AT_EMPTY_PATH, as fstat()'s do,
  // fstatat(); with kStatxAndFstatatOfFds, allow those too where the directory
  // (the low word of the first argument) is AT_FDCWD, and with
  // kStatxAnywhereAndFstatatOfFds, fstatat() there. Where fstatat() is
  // allowed, its number is statx()'s, which never gets that far. A jump skips
  // as many instructions as it says: instruction 1 goes to 10 for another
  // architecture, 3 to 7 for statx() (to 9 where it is refused anywhere), 4 to
  // 10 for any other call, 6 to 10 for an fstat(), and 8 to 9 + cwd_allow_jump
  // for a path from AT_FDCWD.
  const uint32_t fstatat_nr = refused == Refused::kStatx ? __NR_statx : __NR_newfstatat;
  const uint8_t statx_jump = refused == Refused::kStatxAnywhereAndFstatatOfFds ? 5 : 3;
  const bool is_cwd_allowed = refused == Refused::kStatxAndFstatatOfFds ||
                              refused == Refused::kStatxAnywhereAndFstatatOfFds;
  const uint8_t cwd_allow_jump = is_cwd_allowed ? 1 : 0;
  sock_filter filter[] = {
      {BPF_LD | BPF_W | BPF_ABS, 0, 0, offsetof(seccomp_data, arch)},
      {BPF_JMP | BPF_JEQ | BPF_K, 0, 8, kAuditArch},
      {BPF_LD | BPF_W | BPF_ABS, 0, 0, offsetof(seccomp_data, nr)},
      {BPF_JMP | BPF_JEQ | BPF_K, statx_jump, 0, __NR_statx},
      {BPF_JMP | BPF_JEQ | BPF_K, 0, 5, fstatat_nr},
      {BPF_LD | BPF_W | BPF_ABS, 0, 0, offsetof(seccomp_data, args) + 3 * sizeof(uint64_t)},
      {BPF_JMP | BPF_JSET | BPF_K, 3, 0, AT_EMPTY_PATH},
      {BPF_LD | BPF_W | BPF_ABS, 0, 0, offsetof(seccomp_data, args)},
      {BPF_JMP | BPF_JEQ | BPF_K, cwd_allow_jump, 0, static_cast<uint32_t>(AT_FDCWD)},
      {BPF_RET | BPF_K, 0, 0, SECCOMP_RET_ERRNO | (static_cast<uint32_t>(err) & SECCOMP_RET_DATA)},
      {BPF_RET | BPF_K, 0, 0, SECCOMP_RET_ALLOW},
  };
  return SetSeccompFilter(filter, std::size(filter));
}

bool RefuseCalls(std::initializer_list<uint32_t> nrs, int err) {
  // With n calls: instruction 1 goes to 3 + n, which allows, for another
  // architecture; 3 + i, the check of call i (from 0), goes to 4 + n, which
  // refuses, when the number is that call's, and to the next one otherwise. A
  // jump skips at most 255 instructions, and the first skips n + 1.
  if (nrs.size() > 254) {
    return false;
  }
  const auto n = static_cast<uint8_t>(nrs.size());
  std::vector<sock_filter> filter = {
      {BPF_LD | BPF_W | BPF_ABS, 0, 0, offsetof(seccomp_data, arch)},
      {BPF_JMP | BPF_JEQ | BPF_K, 0, static_cast<uint8_t>(n + 1), kAuditArch},
      {BPF_LD | BPF_W | BPF_ABS, 0, 0, offsetof(seccomp_data, nr)},
  };
  uint8_t i = 0;
  for (const uint32_t nr : nrs) {
    filter.push_back({BPF_JMP | BPF_JEQ | BPF_K, static_cast<uint8_t>(n - i), 0, nr});
    ++i;
  }
  filter.push_back({BPF_RET | BPF_K, 0, 0, SECCOMP_RET_ALLOW});
  filter.push_back(
      {BPF_RET | BPF_K, 0, 0, SECCOMP_RET_ERRNO | (static_cast<uint32_t>(err) & SECCOMP_RET_DATA)});
  return SetSeccompFilter(filter.data(), filter.size());
}

bool RefuseDirectoryReads(int err) {
  // glibc before 2.30 reads directories with getdents() where it has one;
  // where there is none (as on aarch64), the list names getdents64() twice,
  // which is harmless.
#ifdef __NR_getdents
  constexpr uint32_t kGetdentsNr = __NR_getdents;
#else
  constexpr uint32_t kGetdentsNr = __NR_getdents64;
#endif
  return RefuseCalls({__NR_getdents64, kGetdentsNr}, err);
}

bool RefuseReads(int err) { return RefuseCalls({__NR_read}, err); }

// Makes an open whose flags, masked with `mask`, are `value` fail with `err` in
// this process from now on; other opens are allowed.
bool RefuseOpensWith(uint32_t mask, uint32_t value, int err) {
  // The flags are the low word of openat()'s third argument and of open()'s
  // second. A jump skips as many instructions as it says; with open(): 1 goes
  // to 10 for another architecture, 3 to 7 for openat(), 4 to 10 for any other
  // call, 6 to 8 after loading open()'s flags, and 9 to 11 for flags that match.
  const uint32_t refuse = SECCOMP_RET_ERRNO | (static_cast<uint32_t>(err) & SECCOMP_RET_DATA);
#ifdef __NR_open
  sock_filter filter[] = {
      {BPF_LD | BPF_W | BPF_ABS, 0, 0, offsetof(seccomp_data, arch)},
      {BPF_JMP | BPF_JEQ | BPF_K, 0, 8, kAuditArch},
      {BPF_LD | BPF_W | BPF_ABS, 0, 0, offsetof(seccomp_data, nr)},
      {BPF_JMP | BPF_JEQ | BPF_K, 3, 0, __NR_openat},
      {BPF_JMP | BPF_JEQ | BPF_K, 0, 5, __NR_open},
      {BPF_LD | BPF_W | BPF_ABS, 0, 0, offsetof(seccomp_data, args) + 1 * sizeof(uint64_t)},
      {BPF_JMP | BPF_JA | BPF_K, 0, 0, 1},
      {BPF_LD | BPF_W | BPF_ABS, 0, 0, offsetof(seccomp_data, args) + 2 * sizeof(uint64_t)},
      {BPF_ALU | BPF_AND | BPF_K, 0, 0, mask},
      {BPF_JMP | BPF_JEQ | BPF_K, 1, 0, value},
      {BPF_RET | BPF_K, 0, 0, SECCOMP_RET_ALLOW},
      {BPF_RET | BPF_K, 0, 0, refuse},
  };
#else
  // Without open(): 1 goes to 7 for another architecture, 3 to 7 for any call
  // but openat(), and 6 to 8 for flags that match.
  sock_filter filter[] = {
      {BPF_LD | BPF_W | BPF_ABS, 0, 0, offsetof(seccomp_data, arch)},
      {BPF_JMP | BPF_JEQ | BPF_K, 0, 5, kAuditArch},
      {BPF_LD | BPF_W | BPF_ABS, 0, 0, offsetof(seccomp_data, nr)},
      {BPF_JMP | BPF_JEQ | BPF_K, 0, 3, __NR_openat},
      {BPF_LD | BPF_W | BPF_ABS, 0, 0, offsetof(seccomp_data, args) + 2 * sizeof(uint64_t)},
      {BPF_ALU | BPF_AND | BPF_K, 0, 0, mask},
      {BPF_JMP | BPF_JEQ | BPF_K, 1, 0, value},
      {BPF_RET | BPF_K, 0, 0, SECCOMP_RET_ALLOW},
      {BPF_RET | BPF_K, 0, 0, refuse},
  };
#endif
  return SetSeccompFilter(filter, std::size(filter));
}

bool RefuseDirectoryOpens(int err) { return RefuseOpensWith(O_DIRECTORY, O_DIRECTORY, err); }

amdsmi_status_t RunWithCallsRefused(const std::function<bool()>& refuse_calls,
                                    const std::function<amdsmi_status_t()>& fn) {
  int fds[2];
  if (pipe(fds) != 0) {
    ADD_FAILURE() << "pipe() failed: " << strerror(errno);
    return AMDSMI_STATUS_UNKNOWN_ERROR;
  }
  const pid_t child = fork();
  if (child < 0) {
    ADD_FAILURE() << "fork() failed: " << strerror(errno);
    close(fds[0]);
    close(fds[1]);
    return AMDSMI_STATUS_UNKNOWN_ERROR;
  }
  if (child == 0) {
    close(fds[0]);
    // A child that hangs ends, rather than the test program waiting for it.
    alarm(60);
    amdsmi_status_t status = AMDSMI_STATUS_NOT_SUPPORTED;
    if (refuse_calls()) {
      // An exception must not unwind into the rest of the test program here.
      try {
        status = fn();
      } catch (const std::exception& e) {
        std::cerr << "Exception in the child: " << e.what() << std::endl;
        status = AMDSMI_STATUS_UNKNOWN_ERROR;
      }
      if (::testing::Test::HasFailure()) {
        status = AMDSMI_STATUS_UNKNOWN_ERROR;
      }
    }
    const ssize_t written = write(fds[1], &status, sizeof(status));
    static_cast<void>(written);
    _exit(0);
  }
  close(fds[1]);
  amdsmi_status_t status = AMDSMI_STATUS_UNKNOWN_ERROR;
  const ssize_t got = read(fds[0], &status, sizeof(status));
  close(fds[0]);
  waitpid(child, nullptr, 0);
  if (got != static_cast<ssize_t>(sizeof(status))) {
    ADD_FAILURE() << "The child did not report a status";
    return AMDSMI_STATUS_UNKNOWN_ERROR;
  }
  return status;
}

}  // namespace amd::smi::testing
