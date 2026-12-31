// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <profiler-hub/cpp/writer/export.hpp>

#include <algorithm>
#include <cstdint>

namespace profiler_hub::writer
{

/**
 * @brief The write API versions this library provides.
 * @note Exported because it is a template argument of basic_writer: Clang hides an
 * instantiation whose template argument has a hidden type.
 */
enum class PROFILER_HUB_API api_version : std::int32_t
{
    v1 = 1,
};

inline constexpr api_version supported_api_versions[] = { api_version::v1 };

/**
 * @brief Satisfied when these headers provide write API version `Api`.
 */
template <api_version Api>
concept supported_api =
    std::ranges::any_of(supported_api_versions,
                        [](api_version version) { return version == Api; });

}  // namespace profiler_hub::writer

namespace profiler_hub
{

/**
 * @brief Tells whether the loaded library provides a write API version.
 * @note Compares against the library found at run time, not the headers. This function is
 * never versioned and never removed.
 * @param version Write API version, the value of PROFILER_HUB_WRITER_API_VERSION
 * @return true when a writer of that version can be constructed
 */
[[nodiscard]] PROFILER_HUB_API bool
is_writer_api_supported(std::int32_t version) noexcept;

}  // namespace profiler_hub
