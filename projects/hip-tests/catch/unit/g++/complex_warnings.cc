/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>

/**
 * Test Description
 * ------------------------
 *  - Checks that hip/hip_complex.h compiles without warnings with a host
 *    compiler: complex_warnings.cpp is built by g++ (and checked by clang in
 *    plain C++ mode) with -std=c++11 -Wall -Wextra -Wundef -Wshadow -Wpedantic
 *    -Werror. The functions built that way must give the expected values.
 * Test source
 * ------------------------
 *  - unit/g++/complex_warnings.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.2
 */

bool test_complex_warnings();

HIP_TEST_CASE(Unit_gcc_hip_complex_warnings) { REQUIRE(test_complex_warnings()); }
