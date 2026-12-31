// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "writer/storage/trace_id.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <random>

namespace profiler_hub::writer
{

trace_id_t
generate_trace_id()
{
    using std::chrono::milliseconds;
    const auto since_epoch = std::chrono::system_clock::now().time_since_epoch();
    const auto timestamp   = static_cast<std::uint64_t>(
        std::chrono::duration_cast<milliseconds>(since_epoch).count());

    std::random_device                           device;
    std::uniform_int_distribution<std::uint64_t> random_bits;
    const std::uint64_t                          high = random_bits(device);
    const std::uint64_t                          low  = random_bits(device);

    // RFC 9562, version 7: 48 bits of milliseconds, the version, 12 random bits, the
    // two variant bits, 62 random bits.
    trace_id_t id;
    id.guid = fmt::format("{:08x}-{:04x}-7{:03x}-{:04x}-{:012x}",
                          (timestamp >> 16U) & 0xFFFFFFFFU,
                          timestamp & 0xFFFFU,
                          high & 0xFFFU,
                          0x8000U | ((low >> 48U) & 0x3FFFU),
                          low & 0xFFFFFFFFFFFFU);

    // A table name without quotes must not contain dashes.
    id.table_suffix = "_" + id.guid;
    std::replace(id.table_suffix.begin(), id.table_suffix.end(), '-', '_');
    return id;
}

}  // namespace profiler_hub::writer
