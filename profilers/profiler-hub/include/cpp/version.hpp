// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace profiler_hub
{

class storage_t;  // declared in storage.hpp, which includes this header

struct version_t
{
    uint32_t major = 0;
    uint32_t minor = 0;
    uint32_t patch = 0;

    /**
     * @brief Format the version as "MAJOR.MINOR.PATCH".
     * @return The version string, for example "3.0.1"
     */
    [[nodiscard]] std::string to_string() const
    {
        return std::to_string(major) + "." + std::to_string(minor) + "." +
               std::to_string(patch);
    }

    /**
     * @brief Compare two versions field by field.
     * @param lhs Left-hand version
     * @param rhs Right-hand version
     * @return true when major, minor, and patch are all equal
     */
    friend bool operator==(const version_t& lhs, const version_t& rhs) noexcept
    {
        return lhs.major == rhs.major && lhs.minor == rhs.minor && lhs.patch == rhs.patch;
    }

    /**
     * @brief Ordering for versions, compared major first, then minor, then patch.
     * @param lhs Left-hand version
     * @param rhs Right-hand version
     * @return true when `lhs` is strictly older than `rhs`
     */
    friend bool operator<(const version_t& lhs, const version_t& rhs) noexcept
    {
        if(lhs.major != rhs.major) return lhs.major < rhs.major;
        if(lhs.minor != rhs.minor) return lhs.minor < rhs.minor;
        return lhs.patch < rhs.patch;
    }
};

/**
 * @brief Version of the client API. It decides which structs a writer accepts and which
 * RocPD schema the writer creates.
 *
 * | API version | Namespace              | RocPD schema                       |
 * |-------------|------------------------|------------------------------------|
 * | v1          | profiler_hub::api::v1  | 3.0.4                              |
 * | v2          | profiler_hub::api::v2  | 3.1.1                              |
 */
enum class api_version : int
{
    v1 = 1,
    v2 = 2,
};

/**
 * @brief Writer of one API version. Only declared here. api_v1.hpp and api_v2.hpp each
 * define their own specialization, so a translation unit that did not include an API
 * version cannot use its writer (the type is incomplete).
 */
template <api_version V>
class writer_t;

/// A storage on the heap gives a writer of API v1, so
/// `writer_t writer{ std::move(storage) }` is a writer_t<api_version::v1>. For another
/// version name the type: `writer_t<api_version::v2> writer{ std::move(storage) }`. A
/// storage that was created for another version throws std::invalid_argument when the
/// writer is made.
writer_t(std::unique_ptr<storage_t>) -> writer_t<api_version::v1>;

/**
 * @brief RocPD schema that a writer creates for an API version.
 * @note Each API version creates the newest schema of its range.
 */
[[nodiscard]] constexpr version_t
schema_version_of(api_version version) noexcept
{
    switch(version)
    {
        case api_version::v1: return version_t{ 3, 0, 4 };
        case api_version::v2: return version_t{ 3, 1, 1 };
    }
    return version_t{};
}

}  // namespace profiler_hub
