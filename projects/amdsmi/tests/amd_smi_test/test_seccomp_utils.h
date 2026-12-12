// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Seccomp filters that make system calls fail in a forked child, so that tests
// can reach the library's error paths for them.

#ifndef TESTS_AMD_SMI_TEST_TEST_SECCOMP_UTILS_H_
#define TESTS_AMD_SMI_TEST_TEST_SECCOMP_UTILS_H_

#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "amd_smi/amdsmi.h"

namespace amd::smi::testing {

#if defined(__x86_64__)
constexpr uint32_t kAuditArch = AUDIT_ARCH_X86_64;
#elif defined(__aarch64__)
constexpr uint32_t kAuditArch = AUDIT_ARCH_AARCH64;
#else
constexpr uint32_t kAuditArch = 0;  // Sets no seccomp filter.
#endif

// Sets `filter`, of `size` instructions, as a seccomp filter of this process.
// Returns false where it cannot be set.
bool SetSeccompFilter(sock_filter* filter, size_t size);

// The stat calls that RefuseStatCalls() refuses.
enum class Refused {
  kStatx,                 // statx()
  kStatxAndFstatat,       // statx() and fstatat() of a path
  kStatxAndFstatatOfFds,  // both, but only through a directory fd, as the
                          // library stats a process's fds: not /proc itself
};

// Makes statx() fail with `err` in this process from now on, as a container's
// seccomp profile that predates statx() does (EPERM), or a kernel without it
// (ENOSYS), and fstatat() of a path too as `refused` says. fstat() is spared:
// opendir() makes it, through the same call as fstatat() since glibc 2.33.
// Returns false where a seccomp filter cannot be set.
bool RefuseStatCalls(int err, Refused refused);

// Makes the calls numbered `nrs` fail with `err` in this process from now on;
// other calls are allowed. Returns false where a seccomp filter cannot be set.
template <size_t N>
bool RefuseCalls(const uint32_t (&nrs)[N], int err) {
  // With n = N calls: instruction 1 goes to 3 + n, which allows, for another
  // architecture; 3 + i, the check of call i (from 0), goes to 4 + n, which
  // refuses, when the number is that call's, and to the next one otherwise.
  static_assert(N <= 254, "A jump skips at most 255 instructions; the first skips N + 1");
  const auto n = static_cast<uint8_t>(N);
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

// Makes getdents64() (and getdents(), where there is one), through which
// readdir() reads a directory, fail with `err` in this process from now on.
// Returns false where a seccomp filter cannot be set.
bool RefuseDirectoryReads(int err);

// Refuses read() with `err` to this process, as a read of a file's contents
// that fails; other calls are allowed.
bool RefuseReads(int err);

// Makes an open of a directory (one with O_DIRECTORY, as opendir() makes it,
// and so one with O_TMPFILE, which holds that bit) fail with `err` in this
// process from now on; other opens are allowed. glibc opens through openat(),
// and through open() before 2.26; openat2() is not filtered. Returns false
// where a seccomp filter cannot be set.
bool RefuseDirectoryOpens(int err);

// Runs `fn` in a forked child once `refuse_calls` has set a seccomp filter
// there, and returns its status: AMDSMI_STATUS_NOT_SUPPORTED where the filter
// cannot be set, and AMDSMI_STATUS_UNKNOWN_ERROR for a failure that `fn`
// records or an exception it throws, which only the child's stderr shows.
amdsmi_status_t RunWithCallsRefused(const std::function<bool()>& refuse_calls,
                                    const std::function<amdsmi_status_t()>& fn);

}  // namespace amd::smi::testing

#endif  // TESTS_AMD_SMI_TEST_TEST_SECCOMP_UTILS_H_
