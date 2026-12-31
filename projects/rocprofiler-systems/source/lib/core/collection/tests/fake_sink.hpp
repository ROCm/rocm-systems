// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/collection/counter_schema.hpp"
#include "core/collection/sink_interface.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <mutex>
#include <span>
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

/** Fake sink: keeps every schema, sample and gap. Equal schemas share an id, a schema
 * without columns throws, as the production sink does. Thread-safe. */
class fake_sink final : public sink_interface
{
public:
    [[nodiscard]] schema_id register_schema(const counter_schema& description) override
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

    void write_sample(schema_id schema, std::uint64_t timestamp_ns,
                      std::span<const double> values) noexcept override
    {
        const std::lock_guard lock(m_mutex);
        m_samples.push_back({ .schema    = schema,
                              .timestamp = timestamp_ns,
                              .values    = { values.begin(), values.end() } });
    }

    void write_gap(std::uint64_t begin_ns) noexcept override
    {
        const std::lock_guard lock(m_mutex);
        m_gaps.push_back(begin_ns);
    }

    [[nodiscard]] std::vector<counter_schema> schemas() const
    {
        const std::lock_guard lock(m_mutex);
        return m_schemas;
    }

    [[nodiscard]] std::vector<recorded_sample> samples() const
    {
        const std::lock_guard lock(m_mutex);
        return m_samples;
    }

    /** begin_ns of every gap, in write order. */
    [[nodiscard]] std::vector<std::uint64_t> gaps() const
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
    std::vector<counter_schema>  m_schemas;
    std::vector<recorded_sample> m_samples;
    std::vector<std::uint64_t>   m_gaps;
};
}  // namespace rocprofsys::collection::testing
