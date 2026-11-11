// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/collection/sink_interface.hpp"
#include "core/counter_schema.hpp"
#include "logger/debug.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <string_view>
#include <utility>
#include <vector>

namespace rocprofsys::pmc::pollers
{
/** The channel of one device of a poller into the sink: its schema, registered once, and
 * the reusable sample buffer written on each poll. */
struct sample_stream
{
    /** Registered schema of the device. */
    collection::schema_id schema = 0;
    /** One value per column. */
    std::vector<double> values;
    /** Poller name and device index, for the log line of a failed read. */
    std::string_view source;
    std::size_t      device_index = 0;
    /** Set when a read threw; the device is not polled again. */
    bool failed = false;

    /** Registers `description` and gives the sample one k_no_value per column. */
    void open(const collection::schema& description, collection::sink_interface& out,
              std::string_view source_name, std::size_t index)
    {
        values.assign(description.columns.size(), collection::k_no_value);
        schema       = out.register_schema(description);
        source       = source_name;
        device_index = index;
    }

    /** Runs `fill_fn` unless the device has failed before. On an exception: logs once
     * (source, device index, what) and sets `failed`, so the device is skipped from then
     * on.
     * @return what `fill_fn` returned, false when it threw or the device had failed */
    template <typename FillFn>
    [[nodiscard]] bool read(FillFn&& fill_fn)
    {
        if(failed)
        {
            return false;
        }
        try
        {
            return std::forward<FillFn>(fill_fn)();
        } catch(const std::exception& error)
        {
            LOG_ERROR("collection: {} device {} disabled: {}", source, device_index,
                      error.what());
        } catch(...)
        {
            LOG_ERROR("collection: {} device {} disabled: unknown exception", source,
                      device_index);
        }
        failed = true;
        return false;
    }
};

/**
 * Polls each device: fill(stream) reads it into stream.samples.values and returns false
 * when there is no sample this time. A throw disables the device (sample_stream::read).
 * Writes each filled sample.
 */
template <typename Stream, typename FillFn>
void
poll_streams(std::vector<Stream>& streams, std::uint64_t timeline_ns,
             collection::sink_interface& out, FillFn&& fill)
{
    for(auto& stream : streams)
    {
        auto& samples = stream.samples;
        if(samples.read([&fill, &stream] { return fill(stream); }))
        {
            out.write_sample({ .schema_id    = samples.schema,
                               .timestamp_ns = timeline_ns,
                               .values       = samples.values });
        }
    }
}
}  // namespace rocprofsys::pmc::pollers
