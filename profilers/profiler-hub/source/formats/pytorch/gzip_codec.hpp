// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <memory>

namespace profiler_hub::pytorch
{
/** @brief The input and output windows of one inflate call; the call advances them. */
struct gzip_buffers_t
{
    unsigned char* next_in{};
    std::size_t    avail_in{};
    unsigned char* next_out{};
    std::size_t    avail_out{};
};

enum class gzip_status_t
{
    ok,
    stream_end,
    buf_error,
    error,
};

/** @brief One gzip decompression, member by member. */
class gzip_stream
{
public:
    gzip_stream()          = default;
    virtual ~gzip_stream() = default;

    gzip_stream(const gzip_stream&)            = delete;
    gzip_stream& operator=(const gzip_stream&) = delete;
    gzip_stream(gzip_stream&&)                 = delete;
    gzip_stream& operator=(gzip_stream&&)      = delete;

    virtual gzip_status_t inflate(gzip_buffers_t& buffers) = 0;

    /** @brief Readies the stream for the next member; false on failure. */
    virtual bool reset() = 0;

    /** @brief The last error text, or null. */
    [[nodiscard]] virtual const char* message() const = 0;
};

class gzip_codec
{
public:
    gzip_codec()          = default;
    virtual ~gzip_codec() = default;

    gzip_codec(const gzip_codec&)            = delete;
    gzip_codec& operator=(const gzip_codec&) = delete;
    gzip_codec(gzip_codec&&)                 = delete;
    gzip_codec& operator=(gzip_codec&&)      = delete;

    /** @brief A stream that reads gzip framing; null when it cannot be set up. */
    [[nodiscard]] virtual std::unique_ptr<gzip_stream> open_stream() const = 0;
};
}  // namespace profiler_hub::pytorch
