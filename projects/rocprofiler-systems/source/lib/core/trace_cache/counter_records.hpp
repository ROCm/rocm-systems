// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/trace_cache/sample_type.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace rocprofsys::trace_cache
{
/** One sample of a schema, as it is written to the trace cache. `values` views a buffer
 * owned by the writer; it only has to live until `store()` returns. */
struct counter_sample
{
    static constexpr type_identifier_t type_identifier =
        type_identifier_t::counter_sample;

    /** metadata_registry counter schema id. */
    std::uint32_t schema_id = 0;
    /** Timeline clock, nanoseconds. */
    std::uint64_t timestamp_ns = 0;
    /** One per column, NaN = no value. */
    std::span<const double> values;

    template <typename Archive>
    void serialize(Archive& archive)
    {
        archive(schema_id, timestamp_ns, values);
    }
};

/** Counter sample read back by the storage parser; same wire format as
 * counter_sample.
 */
struct parsed_counter_sample
{
    static constexpr type_identifier_t type_identifier =
        type_identifier_t::counter_sample;

    std::uint32_t       schema_id    = 0;
    std::uint64_t       timestamp_ns = 0;
    std::vector<double> values;

    template <typename Archive>
    void serialize(Archive& archive)
    {
        archive(schema_id, timestamp_ns, values);
    }
};

/** A pause of all sampled counters; one record per pause, written by the collector. */
struct gap_marker
{
    static constexpr type_identifier_t type_identifier = type_identifier_t::gap_marker;

    std::uint64_t begin_ns = 0;

    template <typename Archive>
    void serialize(Archive& archive)
    {
        archive(begin_ns);
    }
};
}  // namespace rocprofsys::trace_cache
