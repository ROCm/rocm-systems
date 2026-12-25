/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "context.h"
#include "environment.h"
#include "sys.h"

#include <algorithm>
#include <functional>
#include <string_view>

using namespace hipFile;
using namespace std;

namespace {
// Lower-cases an ASCII letter. Unlike std::tolower(), the result doesn't
// depend on the locale.
constexpr char
asciiToLower(char c) noexcept
{
    return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
}

// Compares two strings, ignoring the case of ASCII letters.
constexpr bool
equalsIgnoringCase(std::string_view a, std::string_view b) noexcept
{
    return std::ranges::equal(a, b, std::ranges::equal_to{}, asciiToLower, asciiToLower);
}
}

template <>
std::optional<bool>
Environment::get<bool>(const char *key)
{
    const char *value{Context<Sys>::get()->getenv(key)};
    if (value) {
        if (equalsIgnoringCase(value, "true")) {
            return true;
        }
        if (equalsIgnoringCase(value, "false")) {
            return false;
        }
    }
    return std::nullopt;
}

optional<bool>
Environment::allow_compat_mode()
{
    return Environment::get<bool>(Environment::ALLOW_COMPAT_MODE);
}

optional<bool>
Environment::force_compat_mode()
{
    return Environment::get<bool>(Environment::FORCE_COMPAT_MODE);
}

optional<bool>
Environment::unsupported_file_systems()
{
    return Environment::get<bool>(Environment::UNSUPPORTED_FILE_SYSTEMS);
}

optional<unsigned int>
Environment::stats_level()
{
    return Environment::get<unsigned int>(Environment::STATS_LEVEL);
}

optional<bool>
Environment::host()
{
    return Environment::get<bool>(Environment::HOST);
}

optional<size_t>
Environment::device_stream_pool_size()
{
    return Environment::get<size_t>(Environment::DEVICE_STREAM_POOL_SIZE);
}

optional<bool>
Environment::fallback_bounce_streams()
{
    return Environment::get<bool>(Environment::FALLBACK_BOUNCE_STREAMS);
}
