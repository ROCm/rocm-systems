// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file early_mmap_preload_test.cpp
/// @brief Load a constructor that joins a mapping worker before rocjitsu initializes.

#include <cstdlib>
#include <dlfcn.h>
#include <unistd.h>

__attribute__((constructor)) static void load_mapping_worker() {
  const char *path = std::getenv("RJ_TEST_EARLY_MMAP_WORKER");
  if (!path || !dlopen(path, RTLD_NOW | RTLD_LOCAL)) {
    _exit(EXIT_FAILURE);
  }
}
