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
 *        stream order. The reader keeps NEW_NODE records itself (see
 *        reader::resolve_stack()).
 */
class record_handler_interface
{
public:
    virtual ~record_handler_interface() = default;

    /// One sample; its leaf is a node the reader already knows.
    virtual void on_sample(const sample_record& record) = 0;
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
 * Holds the frame trie that NEW_NODE records build, so a sample's leaf can be
 * turned back into its frames.
 */
class reader
{
public:
    /**
     * @brief Decode the next unit of the stream.
     *
     * @param unit    One whole unit, exactly as one sink call wrote it. Units must
     *                come in the order the writer wrote them, starting with the first.
     * @param handler Receives each SAMPLE, MAPS_INIT and MAPS_DELTA record of the unit.
     * @throws std::runtime_error if the unit is malformed; the message starts with
     *         "call-stack stream: " and names the broken rule.
     * @throws Whatever @p handler throws.
     */
    void feed(std::span<const std::byte> unit, record_handler_interface& handler);

    /**
     * @brief Resolve a leaf node id back to its IP chain.
     *
     * Walks parent pointers in the trie built from NEW_NODE records seen so far.
     * @param leaf_id Leaf node identifier, a node received so far.
     * @return Innermost-first frames matching raw_sample order.
     * @throws std::logic_error if @p leaf_id is not a node received so far.
     */
    [[nodiscard]] std::vector<std::uint64_t> resolve_stack(std::uint32_t leaf_id) const;

private:
    struct node
    {
        std::uint32_t parent_id = 0;
        std::uint64_t ip        = 0;
    };

    void               dispatch(std::uint8_t type_byte, std::span<const std::byte> body,
                                record_handler_interface& handler);
    [[nodiscard]] bool is_node(std::uint32_t node_id) const noexcept;

    void apply_full(std::span<const std::byte> body, record_handler_interface& handler);
    void apply_delta(std::span<const std::byte> body, record_handler_interface& handler);
    void apply_repeat(std::span<const std::byte> body, record_handler_interface& handler);
    [[nodiscard]] snapshot_window& known_window(std::uint32_t    tid,
                                                std::string_view record_name);
    void hand_over(snapshot_window& window, std::uint64_t timestamp_ns, std::uint32_t tid,
                   std::span<const std::byte> head, std::span<const std::byte> tail,
                   record_handler_interface& handler);

    // Node id n is at index n - 1; the writer sends ids 1, 2, 3, ... in order.
    std::vector<node> m_nodes;
    std::uint64_t     m_next_seq = 0;
    // The last snapshot of each thread, by tid.
    std::unordered_map<std::uint32_t, snapshot_window> m_windows;
    // The rebuilt stack that on_snapshot() gets.
    std::vector<std::byte> m_stack;
};

}  // namespace rocprofsys::services::callstack
