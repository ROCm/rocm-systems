// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Minimal host-only stub of <hip/amd_detail/hip_api_trace.hpp> so hip_trace.hpp
// and hip_copy_trace.cpp compile without <hip/hip_runtime.h> or hip_version.h.
// The copy-tracing ABI types themselves come directly from the real header
// <hip/amd_detail/hip_tools_copy.h>.

#pragma once

#include <hip/amd_detail/hip_tools_copy.h>

#include <cstddef>
#include <cstdint>

#define HIP_TOOLS_API_TABLE_MAJOR_VERSION 0
#define HIP_TOOLS_API_TABLE_STEP_VERSION 2

struct hipUUID;
typedef void (*t___hipReportDevices)(size_t numDevices, const hipUUID* uuids);
typedef void (*t___hipTriggerReportDevices)();

struct HipDispatchTable;
struct HipCompilerDispatchTable;

struct HipToolsDispatchTable {
  size_t size;
  t___hipReportDevices __hipReportDevices_fn;
  t___hipTriggerReportDevices __hipTriggerReportDevices_fn;
  t___hipToolsCopy __hipToolsCopy_fn;
};
