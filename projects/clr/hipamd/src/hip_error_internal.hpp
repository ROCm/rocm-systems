/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <hip/hip_runtime_api.h>

// The runtime's own error names and descriptions, defined in hip_error.cpp. Runtime code uses
// these, not the public hipGetErrorName and hipGetErrorString, which go through the dispatch
// table: a tool tracing the table would record calls the application never made.
namespace hip {
const char* ihipGetErrorName(hipError_t hip_error);
const char* ihipGetErrorString(hipError_t hip_error);
}  // namespace hip
