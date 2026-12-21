// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Common includes and compile-time guard for baseline dispatch translation units.
#pragma once
#include "backends.h"
#include "rj_array/rj_array.h"

#if defined(__AVX__) || defined(__BMI__) || defined(__BMI2__) || defined(__POPCNT__) ||            \
    defined(__LZCNT__) || defined(__SSE3__)
#error "Array dispatch must be compiled for baseline x86-64, without global ISA overrides"
#endif
