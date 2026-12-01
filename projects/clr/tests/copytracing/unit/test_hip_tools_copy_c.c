/* Copyright (c) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 *
 * Strict C99 build of the real public header hip_tools_copy.h, reporting its record layout.
 */

#include "hip_tools_copy_abi.h"

#define HIP_TOOLS_COPY_ABI_GET(name, value, lp64) out->name = value;

void hip_tools_copy_get_c_layout(HipToolsCopyAbiLayout* out) {
  HIP_TOOLS_COPY_ABI_FIELDS(HIP_TOOLS_COPY_ABI_GET)
}
