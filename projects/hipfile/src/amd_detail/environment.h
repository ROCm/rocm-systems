/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "context.h"
#include "sys.h"

#include <charconv>
#include <concepts>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <string_view>
#include <system_error>

namespace hipFile {

class Environment {
public:
    /// @brief Get a value from the environment
    /// @param key The name of the variable
    /// @return An optional value of type T if the key was set, nullopt if the key
    /// was not set or had an invalid value for the type T
    template <typename T> static std::optional<T> get(const char *key);

    template <typename T>
        requires std::integral<T> && (!std::same_as<T, bool>)
    static std::optional<T> get(const char *key)
    {
        const char *value{Context<Sys>::get()->getenv(key)};
        if (value == nullptr)
            return std::nullopt;
        const std::string_view sv{value};
        const char *const      end{std::to_address(sv.end())};
        T                      x{};
        auto [ptr, ec]{std::from_chars(sv.data(), end, x, 10)};
        if (ec == std::errc::invalid_argument || ptr != end)
            return std::nullopt;
        else if (ec == std::errc::result_out_of_range)
            return std::numeric_limits<T>::max();
        return x;
    }

    /// @brief Allow I/O operations to fallback to POSIX I/O APIs
    ///
    /// If enabled (default), I/O operations can use the POSIX I/O path if they
    /// cannot be completed by the AIS path.
    /// If disabled, I/O operations that cannot be completed by the AIS path
    /// will be rejected.
    static constexpr const char *const ALLOW_COMPAT_MODE{"HIPFILE_ALLOW_COMPAT_MODE"};

    /// @brief Get the value of HIPFILE_ALLOW_COMPAT_MODE from the environment
    /// @return An optional boolean value if HIPFILE_ALLOW_COMPAT_MODE was set,
    /// nullopt if HIPFILE_ALLOW_COMPAT_MODE was unset or had a value other than
    /// true or false.
    static std::optional<bool> allow_compat_mode();

    /// @brief Force I/O operations to use POSIX I/O APIs
    ///
    /// If enabled, I/O operations will be forced to use the POSIX I/O path.
    /// If disabled (default), I/O operations can use the AIS path if conditions
    /// are satisfied
    static constexpr const char *const FORCE_COMPAT_MODE{"HIPFILE_FORCE_COMPAT_MODE"};

    static std::optional<bool> force_compat_mode();

    /// @brief Control how much information is collected to be reported to ais-stats
    ///
    /// 0 indicates no stats should be recorded.
    /// >= 1 indicates basic stats will be collected.
    static constexpr const char *const STATS_LEVEL{"HIPFILE_STATS_LEVEL"};

    static std::optional<unsigned int> stats_level();

    /// @brief Allow unsupported file systems in the fastpath backend
    ///
    /// If enabled, the fastpath backend will allow I/O on file systems other than
    /// ext4 (with ordered journaling) and xfs. If disabled (default), only supported
    /// file systems are permitted.
    static constexpr const char *const UNSUPPORTED_FILE_SYSTEMS{"HIPFILE_UNSUPPORTED_FILE_SYSTEMS"};

    /// @brief Get the value of HIPFILE_UNSUPPORTED_FILE_SYSTEMS from the environment
    /// @return An optional boolean value if HIPFILE_UNSUPPORTED_FILE_SYSTEMS was set,
    /// nullopt if HIPFILE_UNSUPPORTED_FILE_SYSTEMS was unset or had a value other than
    /// true or false.
    static std::optional<bool> unsupported_file_systems();

    /// @brief Allows IO operations to take place between files and host memory
    ///
    /// If enabled (default), file read/write operations allow host memory registered buffers in
    /// addition to GPU buffers
    static constexpr const char *const HOST{"HIPFILE_HOST"};

    /// @brief Get the value of HIPFILE_HOST from the environment
    /// @return An optional boolean if HIPFILE_HOST was set, nullopt otherwise.
    static std::optional<bool> host();

    /// @brief Get the value of HIPFILE_DEVICE_STREAM_POOL_SIZE from the environment
    ///
    /// An optional unsigned int value if HIPFILE_DEVICE_STREAM_POOL_SIZE was set,
    /// nullopt if HIPFILE_DEVICE_STREAM_POOL_SIZE was unset or had a value other than
    /// a valid unsigned int.
    static constexpr const char *const DEVICE_STREAM_POOL_SIZE{"HIPFILE_DEVICE_STREAM_POOL_SIZE"};

    static std::optional<size_t> device_stream_pool_size();

    /// @brief Run fallback device copies on hipFile's per-GPU bounce streams
    ///
    /// If enabled (default), fallback I/O copies between its bounce buffer and
    /// device memory on a pool of per-GPU streams. If disabled, the copies run
    /// on the default stream.
    static constexpr const char *const FALLBACK_BOUNCE_STREAMS{"HIPFILE_FALLBACK_BOUNCE_STREAMS"};

    /// @brief Get the value of HIPFILE_FALLBACK_BOUNCE_STREAMS from the environment
    /// @return An optional boolean if HIPFILE_FALLBACK_BOUNCE_STREAMS was set to
    /// true or false, nullopt otherwise.
    static std::optional<bool> fallback_bounce_streams();
};

/// @brief Get a boolean value from the environment
///
/// Accepts "true" or "false", ignoring case. Defined in environment.cpp.
template <> std::optional<bool> Environment::get<bool>(const char *key);
}
