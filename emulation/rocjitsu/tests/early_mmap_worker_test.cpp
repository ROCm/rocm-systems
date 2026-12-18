// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file early_mmap_worker_test.cpp
/// @brief Join a worker that maps memory while dlopen holds the loader lock.

#include <cerrno>
#include <cstdlib>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {

template <size_t N> [[noreturn]] void fail(const char (&message)[N]) {
  ssize_t ignored = write(STDERR_FILENO, message, N - 1);
  static_cast<void>(ignored);
  _exit(EXIT_FAILURE);
}

void *map_page(void *) {
  errno = 0;
  if (mmap(nullptr, 0, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) != MAP_FAILED ||
      errno != EINVAL) {
    fail("early mmap preload: zero-length mmap did not fail with EINVAL\n");
  }

  void *ptr = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (ptr == MAP_FAILED) {
    fail("early mmap preload: mmap failed\n");
  }

  static_cast<char *>(ptr)[0] = 7;
  void *grown = mremap(ptr, 4096, 8192, MREMAP_MAYMOVE);
  if (grown == MAP_FAILED || static_cast<char *>(grown)[0] != 7) {
    fail("early mmap preload: mremap did not preserve the page\n");
  }
  static_cast<char *>(grown)[4096] = 8;

  errno = 0;
  if (munmap(grown, 0) == 0 || errno != EINVAL) {
    fail("early mmap preload: zero-length munmap did not fail with EINVAL\n");
  }

  if (munmap(grown, 8192) != 0) {
    fail("early mmap preload: munmap failed\n");
  }
  return nullptr;
}
} // namespace

__attribute__((constructor)) static void early_mmap_constructor() {
  pthread_t worker;
  if (pthread_create(&worker, nullptr, map_page, nullptr) || pthread_join(worker, nullptr)) {
    fail("early mmap preload: worker failed\n");
  }
}
