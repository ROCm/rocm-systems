// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

// Harness shared by every section. A section is one function `void
// Section_<name>()` in section_<name>.cpp, listed in kSections
// (coverage_extended.cpp). Each section runs in its own process, so a crash or
// a changed environment variable in one section cannot affect another.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

extern int g_checks, g_fail;
// CHECK: the condition must hold. ANY: the call must return (any status); used
// for invalid input that must not crash.
#define CHECK(c)                                                               \
  do {                                                                         \
    ++g_checks;                                                                \
    if (!(c)) {                                                                \
      ++g_fail;                                                                \
      std::printf("  FAIL %s:%d %s\n", __FILE__, __LINE__, #c);                \
    }                                                                          \
  } while (0)
#define ANY(c)                                                                 \
  do {                                                                         \
    ++g_checks;                                                                \
    (void)(c);                                                                 \
  } while (0)

using Bytes = std::vector<uint8_t>;

const std::vector<Bytes> &Images(); // contents of every .jpg/.jpeg under the
                                    // --images directories, sorted by path
