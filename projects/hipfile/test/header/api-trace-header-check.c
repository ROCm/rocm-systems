/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

/* Compiled as C11, and as C++11 from a copy in the build directory, to
 * check that hipfile-api-trace.h is valid in both languages (see
 * CMakeLists.txt). hipfile-api-trace.h is included first to check that
 * it's self-contained.
 */

#include <hipfile-api-trace.h>

/* A macro is only checked where it's expanded, so this uses every
 * macro hipfile-api-trace.h defines
 */
int hipfile_api_trace_header_check_macros[] = {
    HIPFILE_RUNTIME_API_TABLE_MAJOR_VERSION,
    HIPFILE_RUNTIME_API_TABLE_STEP_VERSION,
};
