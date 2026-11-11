// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/collection/sink_interface.hpp"
#include "core/counter_schema.hpp"
#include "core/trace_cache/counter_records.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace rocprofsys::collection::testing
{
/** A sample copied out of the writer's sample buffer. */
struct recorded_sample
{
    schema_id           schema    = 0;
    std::uint64_t       timestamp = 0;
    std::vector<double> values;
};

struct recorded_gap
{
    std::uint64_t begin_ns = 0;
    std::uint64_t end_ns   = 0;
};

/** Fake sink: keeps every schema, sample and gap. Equal schemas share an id, a schema
 * without columns throws, as the production sink does. Thread-safe. */
class fake_sink final : public sink_interface
{
public:
    [[nodiscard]] schema_id register_schema(const schema& description) override
    {
        if(description.columns.empty())
        {
            throw std::invalid_argument("fake_sink: schema without columns");
        }
        const std::lock_guard lock(m_mutex);
        const auto            found = std::ranges::find(m_schemas, description);
        if(found != m_schemas.end())
        {
            return static_cast<schema_id>(std::distance(m_schemas.begin(), found));
        }
        m_schemas.push_back(description);
        return static_cast<schema_id>(m_schemas.size() - 1);
    }

    void write_sample(const trace_cache::counter_sample& sample) noexcept override
    {
        const std::lock_guard lock(m_mutex);
        m_samples.push_back({ .schema    = sample.schema_id,
                              .timestamp = sample.timestamp_ns,
                              .values = { sample.values.begin(), sample.values.end() } });
    }

    void write_gap(std::uint64_t begin_ns, std::uint64_t end_ns) noexcept override
    {
        const std::lock_guard lock(m_mutex);
        m_gaps.push_back({ .begin_ns = begin_ns, .end_ns = end_ns });
    }

    [[nodiscard]] std::vector<schema> schemas() const
    {
        const std::lock_guard lock(m_mutex);
        return m_schemas;
    }

    [[nodiscard]] std::vector<recorded_sample> samples() const
    {
        const std::lock_guard lock(m_mutex);
        return m_samples;
    }

    [[nodiscard]] std::vector<recorded_gap> gaps() const
    {
        const std::lock_guard lock(m_mutex);
        return m_gaps;
    }

    /** Samples written for one schema, in write order. */
    [[nodiscard]] std::vector<recorded_sample> samples_of(schema_id wanted) const
    {
        const std::lock_guard        lock(m_mutex);
        std::vector<recorded_sample> result;
        std::ranges::copy_if(
            m_samples, std::back_inserter(result),
            [wanted](const recorded_sample& item) { return item.schema == wanted; });
        return result;
    }

private:
    mutable std::mutex           m_mutex;
    std::vector<schema>          m_schemas;
    std::vector<recorded_sample> m_samples;
    std::vector<recorded_gap>    m_gaps;
};
}  // namespace rocprofsys::collection::testing
