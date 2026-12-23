// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file reader.hpp
 * @brief Decoder for the call-stack sampler's stream.
 *
 * The stream is a sequence of units, one per sink call of the writer: an
 * 8-byte chunk_seq, then the chunk's records. The reader takes one whole
 * unit per feed() and throws on anything the writer cannot produce.
 */

#include "services/callstack/records.hpp"
#include "services/callstack/snapshot_codec.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace rocprofsys::services::callstack
{

/**
 * @brief Receives the records that reader::feed() decodes, one call per record, in
 *        stream order.
 */
class record_handler_interface
{
public:
    virtual ~record_handler_interface() = default;

    /// One raw snapshot, rebuilt; not unwound yet.
    virtual void on_snapshot(const snapshot_record& record) = 0;
    /// Modules loaded when sampling started.
    virtual void on_maps_init(const maps_init_record& record) = 0;
    /// A module loaded or unloaded later.
    virtual void on_maps_delta(const maps_delta_record& record) = 0;

protected:
    record_handler_interface()                                           = default;
    record_handler_interface(const record_handler_interface&)            = default;
    record_handler_interface& operator=(const record_handler_interface&) = default;
};

/**
 * @brief Symmetric counterpart of chunk_framer: decodes one process's stream.
 *
 * Holds each thread's last snapshot, which the delta and repeat records build on.
 */
class reader
{
public:
    /**
     * @brief Decode the next unit of the stream.
     *
     * @param unit    One whole unit, exactly as one sink call wrote it. Units must
     *                come in the order the writer wrote them, starting with the first.
     * @param handler Receives each snapshot, MAPS_INIT and MAPS_DELTA record of the unit.
     * @throws std::runtime_error if the unit is malformed; the message starts with
     *         "call-stack stream: " and names the broken rule.
     * @throws Whatever @p handler throws.
     */
    void feed(std::span<const std::byte> unit, record_handler_interface& handler);

private:
    void dispatch(std::uint8_t type_byte, std::span<const std::byte> body,
                  record_handler_interface& handler);

    void apply_full(std::span<const std::byte> body, record_handler_interface& handler);
    void apply_delta(std::span<const std::byte> body, record_handler_interface& handler);
    void apply_repeat(std::span<const std::byte> body, record_handler_interface& handler);
    [[nodiscard]] snapshot_window& known_window(std::uint32_t    tid,
                                                std::string_view record_name);

    struct sample_key
    {
        std::uint64_t timestamp_ns = 0;
        std::uint32_t tid          = 0;
    };

    // The stack bytes before and after the words that the window holds.
    struct stack_edges
    {
        std::span<const std::byte> head;
        std::span<const std::byte> tail;
    };

    void hand_over(snapshot_window& window, sample_key sample, stack_edges edges,
                   record_handler_interface& handler);

    std::uint64_t m_next_seq = 0;
    // The last snapshot of each thread, by tid.
    std::unordered_map<std::uint32_t, snapshot_window> m_windows;
    // The rebuilt stack that on_snapshot() gets.
    std::vector<std::byte> m_stack;
};

}  // namespace rocprofsys::services::callstack
