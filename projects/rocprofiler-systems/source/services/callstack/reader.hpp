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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include <cpu_snap/core/records.hpp>
#include <cpu_snap/core/types.hpp>

namespace rocprofsys::callstack
{

/**
 * @brief Symmetric counterpart of chunk_framer.
 *
 * feed() is the sole mutating entry point. It decodes one unit and
 * synchronously invokes the event callback for each record in it.
 */
class reader
{
public:
    reader();
    ~reader();

    reader(const reader&)            = delete;
    reader& operator=(const reader&) = delete;
    reader(reader&&)                 = delete;
    reader& operator=(reader&&)      = delete;

    /**
     * @brief Install or replace the event callback.
     *
     * The record_variant reference passed to @p fn is valid only for
     * the duration of the call; copy out if the host needs it longer.
     * @param fn Callback to install, or a null function to silence
     *           emissions.
     */
    void on_event(::cpu_snap::core::event_fn fn);

    /**
     * @brief Decode the next unit of the stream.
     *
     * @param unit One whole unit, exactly as one sink call wrote it. Units must
     *             come in the order the writer wrote them, starting with the first.
     * @throws std::runtime_error if the unit is malformed; the message starts with
     *         "call-stack stream: " and names the broken rule.
     * @throws Whatever the event callback throws.
     */
    void feed(std::span<const std::byte> unit);

    /**
     * @brief Resolve a leaf node id back to its IP chain.
     *
     * Walks parent pointers in the trie view assembled from NEW_NODE
     * records seen so far.
     * @param leaf_id Leaf node identifier, a node received so far.
     * @return Innermost-first frames matching raw_sample order.
     * @throws std::logic_error if @p leaf_id is not a node received so far.
     */
    [[nodiscard]] std::vector<std::uint64_t> resolve_stack(std::uint32_t leaf_id) const;

private:
    struct impl;
    std::unique_ptr<impl> m_impl;
};

}  // namespace rocprofsys::callstack
