// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "library_checker.hpp"
#include "common/version.hpp"

#include <profiler-hub/cpp/writer/api_version.hpp>

#include <fmt/format.h>

#include <stdexcept>
#include <string>
#include <string_view>

namespace rocprofsys::library_checker
{

namespace
{

std::string
format_version_mismatch(std::string_view library_name, const version& built,
                        const version& loaded)
{
    return fmt::format("{} version mismatch: built against v{}.{}.{} but v{}.{}.{} is "
                       "loaded",
                       library_name, built.major, built.minor, built.patch, loaded.major,
                       loaded.minor, loaded.patch);
}

}  // namespace

void
check_version(std::string_view library_name, const version& built, const version& loaded)
{
    if(built == loaded)
    {
        return;
    }

    throw std::runtime_error{ fmt::format(
        "{}. Check LD_LIBRARY_PATH and the installed {}.",
        format_version_mismatch(library_name, built, loaded), library_name) };
}

void
check_profiler_hub_version_mismatch()
{
    if(!profiler_hub::is_writer_api_supported(PROFILER_HUB_WRITER_API_VERSION))
    {
        throw std::runtime_error{ fmt::format(
            "Loaded profiler-hub does not support writer API v{}",
            PROFILER_HUB_WRITER_API_VERSION) };
    }
}

}  // namespace rocprofsys::library_checker
