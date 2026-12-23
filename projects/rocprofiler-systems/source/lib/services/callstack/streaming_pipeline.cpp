// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Implementation of streaming_pipeline. See the
// header for the contract.

#include "services/callstack/streaming_pipeline.hpp"
#include "services/callstack/chunk_framer.hpp"
#include "services/callstack/dl_module_watcher.hpp"
#include "services/callstack/records.hpp"
#include "services/callstack/snapshot_codec.hpp"
#include "services/callstack/time.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <sys/types.h>
#include <utility>

namespace rocprofsys::services::callstack
{

namespace
{

static_assert(snapshot_encoder::k_full_prefix_bytes + k_snapshot_stack_bytes <=
                  k_max_record_body_bytes,
              "a full snapshot of the largest stack copy must fit into one record");

chunk_framer::config
make_framer_cfg(const streaming_pipeline::config& cfg)
{
    return chunk_framer::config{
        .chunk_bytes = cfg.chunk_bytes,
    };
}

}  // namespace

streaming_pipeline::streaming_pipeline(config cfg)
: m_cfg(std::move(cfg))
, m_framer(make_framer_cfg(m_cfg), m_cfg.sink)
, m_maps{ m_cfg.clock }
{
    if(!m_cfg.sink)
    {
        throw std::invalid_argument("streaming_pipeline: sink_fn must not be null");
    }
    if(m_cfg.module_iterator_for_tests)
    {
        m_maps.set_iterator_for_tests(m_cfg.module_iterator_for_tests);
    }

    m_framer.start();

    try
    {
        m_framer.write_split(m_maps.snapshot());
    } catch(...)
    {
        ++m_internal_errors;
    }
}

// Writes nothing: a sink that throws here would end the process.
streaming_pipeline::~streaming_pipeline() = default;

void
streaming_pipeline::on_snapshot(pid_t tid, snapshot_window& previous,
                                const callstack::snapshot& now)
{
    if(m_cfg.total_counter)
    {
        m_cfg.total_counter->fetch_add(1, std::memory_order_relaxed);
    }
    if(m_finalized) return;

    const auto record = m_encoder.encode(previous, static_cast<std::uint32_t>(tid), now);
    m_framer.write_encoded(record.type, record.body);

    auto& records = record.type == record_type::snapshot_full    ? m_full_snapshots
                    : record.type == record_type::snapshot_delta ? m_delta_snapshots
                                                                 : m_repeat_snapshots;
    records.fetch_add(1, std::memory_order_relaxed);
    m_snapshot_bytes.fetch_add(k_record_header_bytes + record.body.size(),
                               std::memory_order_relaxed);
}

std::uint64_t
streaming_pipeline::poll_modules()
{
    for(const auto& delta : m_maps.poll())
    {
        m_framer.write(delta);
    }
    return m_maps.last_observed_ns();
}

void
streaming_pipeline::on_lost(std::uint64_t lost_count) noexcept
{
    if(m_cfg.lost_counter)
        m_cfg.lost_counter->fetch_add(lost_count, std::memory_order_relaxed);
    if(m_finalized) return;

    m_lost_total += lost_count;
}

void
streaming_pipeline::finalize()
{
    if(m_finalized) return;
    m_finalized = true;

    auto deltas = m_maps.poll();
    for(auto& delta : deltas)
    {
        m_framer.write(delta);
    }

    m_framer.flush();
}

void
streaming_pipeline::abandon() noexcept
{
    m_finalized = true;
}

std::uint64_t
streaming_pipeline::lost_total() const noexcept
{
    return m_lost_total.load(std::memory_order_relaxed);
}

std::uint64_t
streaming_pipeline::internal_errors() const noexcept
{
    return m_internal_errors.load(std::memory_order_relaxed);
}

streaming_pipeline::stats
streaming_pipeline::snapshot() const noexcept
{
    return { m_internal_errors.load(std::memory_order_relaxed),
             m_full_snapshots.load(std::memory_order_relaxed),
             m_delta_snapshots.load(std::memory_order_relaxed),
             m_repeat_snapshots.load(std::memory_order_relaxed),
             m_snapshot_bytes.load(std::memory_order_relaxed) };
}

}  // namespace rocprofsys::services::callstack
