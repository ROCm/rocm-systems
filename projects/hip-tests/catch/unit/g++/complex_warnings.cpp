/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// This file is compiled by a host compiler with
// -std=c++11 -Wall -Wextra -Wundef -Wshadow -Wpedantic -Werror (see CMakeLists.txt).
// hip_complex.h and the headers it includes must not give a warning.
#include <hip/hip_complex.h>

bool test_complex_warnings() {
  hipFloatComplex a = make_hipFloatComplex(1.0f, 2.0f);
  hipFloatComplex b = hipCmulf(a, hipConjf(a));
  hipDoubleComplex c = make_hipDoubleComplex(3.0, 4.0);
  float3 v = make_float3(1.0f, -2.0f, 3.0f);
  float3 n = -v;
  return hipCrealf(b) == 5.0f && hipCimagf(b) == 0.0f && hipCabs(c) == 5.0 && n.x == -1.0f &&
         n.y == 2.0f && n.z == -3.0f;
}
