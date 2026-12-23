// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file rocjitsu_memory.cpp
/// @brief Start the keeper with its owner PID, listener name and inherited control descriptors.

#include "rocjitsu/kmd/linux/memory_keeper.h"

#include <charconv>
#include <cstring>

int main(int argc, char **argv) {
  if (argc != 3) {
    return 1;
  }
  pid_t owner = 0;
  const char *end = argv[1] + std::strlen(argv[1]);
  auto parsed = std::from_chars(argv[1], end, owner);
  if (parsed.ec != std::errc{} || parsed.ptr != end || owner <= 0) {
    return 1;
  }
  // The keeper runs without the interposer. Leave the table unresolved so
  // host calls use libc directly and retain their syscall fallbacks.
  rocjitsu::kmd::run_memory_keeper(owner, argv[2]);
}
