/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/

/* Host-only coverage: no CUDA/NCCL/GTest dependency. Build directly with
 * c++ -std=c++17 -I../src env_parse_test.cc -o /tmp/env_parse_test
 * or use the Make/CMake target env_parse_test. */
#include <cstdio>
#include <cstdlib>
#include <limits>

#include "m2n_env_parse.h"

#define CHECK(condition) do { \
  if (!(condition)) { \
    std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #condition); \
    std::exit(1); \
  } \
} while (0)

static bool sizeIs(const char* s, size_t expected, bool allowZero = false) {
  size_t v = 12345;
  return parseM2nEnvSize(s, &v, allowZero) && v == expected;
}

static bool sizeRejected(const char* s, bool allowZero = false) {
  size_t v = 12345;
  return !parseM2nEnvSize(s, &v, allowZero) && v == 12345;
}

int main() {
  CHECK(sizeIs("4194304", 4194304));
  CHECK(sizeIs("+64", 64));
  CHECK(sizeIs("  128", 128));
  CHECK(sizeIs("512k", 512ull << 10));
  CHECK(sizeIs("512K", 512ull << 10));
  CHECK(sizeIs("8M", 8ull << 20));
  CHECK(sizeIs("8m", 8ull << 20));
  CHECK(sizeIs("8MB", 8ull << 20));
  CHECK(sizeIs("8MiB", 8ull << 20));
  CHECK(sizeIs("8mib", 8ull << 20));
  CHECK(sizeIs("2G", 2ull << 30));
  CHECK(sizeIs("2GiB", 2ull << 30));
  CHECK(sizeIs("0", 0, true));
  CHECK(sizeIs("0K", 0, true));

  CHECK(sizeRejected("0"));
  CHECK(sizeRejected("0M"));
  CHECK(sizeRejected(""));
  CHECK(sizeRejected("M"));
  CHECK(sizeRejected("-1"));
  CHECK(sizeRejected("8 M"));
  CHECK(sizeRejected("8M "));
  CHECK(sizeRejected("8T"));
  CHECK(sizeRejected("8Mi"));
  CHECK(sizeRejected("8iB"));
  CHECK(sizeRejected("8B"));
  CHECK(sizeRejected("8MBB"));
  CHECK(sizeRejected("1.5M"));
  CHECK(sizeRejected("0x10"));
  CHECK(sizeRejected("99999999999999999999"));
  CHECK(sizeRejected("17179869185G"));
  CHECK(sizeRejected(nullptr));

  size_t v = 0;
  CHECK(!parseM2nEnvSize("8M", nullptr, false));
  CHECK(parseM2nEnvSize("16777215G", &v, false) && v == (16777215ull << 30));

  std::printf("env_parse_test: OK\n");
  return 0;
}
