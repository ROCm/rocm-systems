// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file stream_writer.hpp
 * @brief Writes a call-stack sampler's stream as the sampler does, for the tests of its
 *        post-processing.
 */

#include "core/trace_cache/sample_type.hpp"
#include "services/callstack/chunk_framer.hpp"
#include "services/callstack/records.hpp"
#include "services/callstack/snapshot_codec.hpp"
#include "services/callstack/snapshot_regs.hpp"
#include "services/callstack/snapshot_ring.hpp"
#include "services/callstack/tests/captured_stack.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace rocprofsys::trace_cache::testing
{

/// One process's stream. Its chunks decode only in the order take_chunks() gives them.
class stream_writer
{
    using module_info       = services::callstack::module_info;
    using maps_delta_record = services::callstack::maps_delta_record;
    using captured_stack    = services::callstack::captured_stack;

public:
    stream_writer() { m_framer->start(); }

    void modules(const services::callstack::maps_init_record& record)
    {
        m_framer->write_split(record);
    }

    void load(std::uint64_t timestamp_ns, module_info module)
    {
        delta(timestamp_ns, maps_delta_record::op::add, std::move(module));
    }

    void unload(std::uint64_t timestamp_ns, module_info module)
    {
        delta(timestamp_ns, maps_delta_record::op::remove, std::move(module));
    }

    /// More CPU time than there is between two samples: the thread never waited.
    static constexpr std::uint64_t k_ran_all_the_time = 1'000'000'000'000;

    /// A sample with nothing to unwind above @p instruction.
    void snapshot(std::uint32_t tid, std::uint64_t timestamp_ns,
                  std::uint64_t instruction,
                  std::uint64_t cpu_time_ns = k_ran_all_the_time)
    {
        constexpr std::uint64_t k_stack_address = 0x7ffd'0000'1000;

        captured_stack captured;
        captured.regs[services::callstack::k_slot_rip] = instruction;
        captured.regs[services::callstack::k_slot_rsp] = k_stack_address;
        captured.stack_addr                            = k_stack_address;
        captured.stack.resize(sizeof(std::uint64_t));
        snapshot(tid, timestamp_ns, captured, cpu_time_ns);
    }

    void snapshot(std::uint32_t tid, std::uint64_t timestamp_ns,
                  const captured_stack& captured,
                  std::uint64_t         cpu_time_ns = k_ran_all_the_time)
    {
        // The sampler's copy starts below RSP, with zeros here, and is no longer than
        // this; a record holds no more.
        constexpr std::size_t k_below = services::callstack::k_snapshot_bytes_below_rsp;
        const auto            size    = std::min<std::size_t>(
            k_below + captured.stack.size(), services::callstack::k_snapshot_stack_bytes);
        std::vector<std::uint8_t> stack(size);
        std::ranges::transform(
            std::span{ captured.stack }.first(size - k_below), stack.begin() + k_below,
            [](std::byte value) { return static_cast<std::uint8_t>(value); });

        // As from the sampler, no more CPU time than the clock has counted.
        const services::callstack::snapshot now{
            .timestamp_ns    = timestamp_ns,
            .cpu_time_ns     = std::min(cpu_time_ns, timestamp_ns),
            .stack_base_addr = captured.stack_addr - k_below,
            .stack_size      = static_cast<std::uint32_t>(size),
            .regs            = captured.regs,
            .stack           = stack.data()
        };
        const auto record = m_encoder->encode(m_windows[tid], tid, now);
        m_framer->write_encoded(record.type, record.body);
    }

    /// What was written since the last call.
    [[nodiscard]] std::vector<callstack_chunk> take_chunks()
    {
        m_framer->flush();
        return std::exchange(m_chunks, {});
    }

private:
    void delta(std::uint64_t timestamp_ns, maps_delta_record::op operation,
               module_info module)
    {
        m_framer->write(maps_delta_record{ .timestamp_ns = timestamp_ns,
                                           .operation    = operation,
                                           .module       = std::move(module) });
    }

    std::vector<callstack_chunk> m_chunks;
    // On the heap: each holds a large buffer.
    std::unique_ptr<services::callstack::chunk_framer> m_framer =
        std::make_unique<services::callstack::chunk_framer>(
            [this](std::span<const std::byte> unit) {
                std::vector<std::uint8_t> bytes(unit.size());
                std::ranges::transform(unit, bytes.begin(), [](std::byte value) {
                    return static_cast<std::uint8_t>(value);
                });
                m_chunks.emplace_back(std::move(bytes));
            });
    std::unique_ptr<services::callstack::snapshot_encoder> m_encoder =
        std::make_unique<services::callstack::snapshot_encoder>();
    std::map<std::uint32_t, services::callstack::snapshot_window> m_windows;
};

}  // namespace rocprofsys::trace_cache::testing
