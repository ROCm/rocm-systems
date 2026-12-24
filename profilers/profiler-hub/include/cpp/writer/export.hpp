// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @brief Marks a declaration as part of the exported write API.
 * @note The writer is compiled with hidden visibility, so only what carries this macro
 * can be used from outside the shared library. Windows exports every symbol instead.
 */
#if defined(__GNUC__) && !defined(_WIN32)
#    define PROFILER_HUB_API __attribute__((visibility("default")))
#else
#    define PROFILER_HUB_API
#endif
