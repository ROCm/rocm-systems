// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// The only header a writer client includes. Define PROFILER_HUB_WRITER_API_VERSION in the
// build to pin the write API version. profiler_hub::writer_t and
// profiler_hub::writer_types::... then name the types of that version.

#include <profiler-hub/cpp/writer/api_version.hpp>

#if !defined(PROFILER_HUB_WRITER_API_VERSION)
#    error                                                                               \
        "PROFILER_HUB_WRITER_API_VERSION is not set. Define it to the write API version this program uses, for example -DPROFILER_HUB_WRITER_API_VERSION=1. The versions are listed in profiler-hub/cpp/writer/api_version.hpp."
#endif

#include <profiler-hub/cpp/writer/api_traits.hpp>
#include <profiler-hub/cpp/writer/basic_writer.hpp>

namespace profiler_hub
{

static_assert(
    writer::supported_api<
        static_cast<writer::api_version>(PROFILER_HUB_WRITER_API_VERSION)>,
    "PROFILER_HUB_WRITER_API_VERSION names a write API version these headers do not "
    "provide. See profiler-hub/cpp/writer/api_version.hpp for the versions.");

/**
 * @brief The writer of the pinned write API version.
 */
using writer_t = writer::basic_writer<static_cast<writer::api_version>(
    PROFILER_HUB_WRITER_API_VERSION)>;

namespace writer_types
{
#if PROFILER_HUB_WRITER_API_VERSION == 1
using namespace writer::v1;
#else
#    error                                                                               \
        "PROFILER_HUB_WRITER_API_VERSION names a write API version these headers do not provide. See profiler-hub/cpp/writer/api_version.hpp for the versions."
#endif
}  // namespace writer_types

}  // namespace profiler_hub
