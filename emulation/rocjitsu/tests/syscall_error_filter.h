// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <gtest/gtest.h>
#include <iterator>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <optional>
#include <string_view>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>

// Error injection on build hosts with older kernel headers.
#ifndef SYS_pidfd_open
#ifdef __NR_pidfd_open
#define SYS_pidfd_open __NR_pidfd_open
#else
#define SYS_pidfd_open 434
#endif
#endif

#ifndef SYS_close_range
#ifdef __NR_close_range
#define SYS_close_range __NR_close_range
#else
#define SYS_close_range 436
#endif
#endif

namespace rocjitsu::test {

// Some CTest versions leak their temporary log to the child. Tests
// of the no-spare path need a table containing only known files,
// including on kernels without descriptor-based statmount.
inline void close_inherited_test_log() {
  char path[4096];
  const auto n = readlink("/proc/self/fd/3", path, sizeof(path));
  if (n > 0 && n < static_cast<ssize_t>(sizeof(path))) {
    const std::string_view name(path, static_cast<size_t>(n));
    constexpr std::string_view prefix = "/Testing/Temporary/LastTest.log.tmp";
    const auto marker = name.rfind(prefix);
    if (marker != name.npos && name.find('/', marker + prefix.size()) == name.npos) {
      EXPECT_EQ(close(3), 0);
    }
  }
}

// Apply one errno to the calling thread and children it subsequently creates.
// Optionally compare the low word of one argument (the second by default).
inline void set_syscall_error(unsigned number, unsigned error,
                              std::optional<unsigned> command = std::nullopt,
                              unsigned argument = 1) {
  ASSERT_LT(argument, 6u);
  const unsigned offset =
      static_cast<unsigned>(offsetof(seccomp_data, args) + argument * sizeof(__u64));
  sock_filter filter[] = {
      BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
      BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, number, static_cast<unsigned char>(command ? 0 : 2), 3),
      BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offset),
      BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, command.value_or(0), 0, 1),
      BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | error),
      BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
  };
  sock_fprog program{static_cast<unsigned short>(std::size(filter)), filter};
  ASSERT_EQ(prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), 0);
  ASSERT_EQ(prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program), 0);
}

} // namespace rocjitsu::test
