// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/**
 * @file reader.cpp
 * @brief Implementation of rocprofsys::services::callstack::reader.
 *
 * Each feed() gets one whole unit: an 8-byte chunk_seq and the chunk's
 * records, exactly as one sink call wrote them. A malformed unit throws
 * std::runtime_error. The decode helpers in the anonymous namespace below
 * turn one record body into its record.
 */

#include "services/callstack/reader.hpp"
#include "services/callstack/records.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

static_assert(std::endian::native == std::endian::little,
              "the wire format is little-endian only");

#include <fmt/format.h>

namespace rocprofsys::services::callstack
{

namespace
{

// NOLINTBEGIN(readability-identifier-naming): k_*-lowercase project convention
constexpr std::size_t k_chunk_header_bytes  = sizeof(chunk_header);
constexpr std::size_t k_record_header_bytes = 3;   // u8 type, u16 body_size
constexpr std::size_t k_fixed_body_bytes    = 16;  // NEW_NODE, SAMPLE
// NOLINTEND(readability-identifier-naming)

/**
 * @brief Throws for a malformed unit (decision 1). Post-processing logs the message and
 *        stops reading that process's cache file.
 */
template <typename... Args>
[[noreturn]] void
malformed(fmt::format_string<Args...> format, Args&&... args)
{
    throw std::runtime_error("call-stack stream: " +
                             fmt::format(format, std::forward<Args>(args)...));
}

/**
 * @brief Load a little-endian POD from a byte buffer.
 *
 * Reads `sizeof(T)` bytes from @p src using memcpy (defined behavior
 * regardless of source alignment) and returns the value in host byte
 * order. Wire format is little-endian on x86_64; no swap needed.
 *
 * @tparam T   Trivially-copyable type (typically std::uint32_t / u64).
 * @param  src Pointer to at least sizeof(T) bytes of input.
 * @return     The loaded value.
 */
template <typename T>
T
load_le(const std::byte* src) noexcept
{
    T value{};
    std::memcpy(&value, src, sizeof(T));
    return value;
}

void
check_fixed_size(std::string_view name, std::span<const std::byte> body)
{
    if(body.size() != k_fixed_body_bytes)
    {
        malformed("{} body is {} bytes, expected {}", name, body.size(),
                  k_fixed_body_bytes);
    }
}

/** @brief Decode a NEW_NODE record body (16 bytes). */
[[nodiscard]] new_node_record
decode_new_node(std::span<const std::byte> body)
{
    check_fixed_size("NEW_NODE", body);
    new_node_record out{};
    out.node_id   = load_le<std::uint32_t>(body.data());
    out.parent_id = load_le<std::uint32_t>(body.data() + 4);
    out.ip        = load_le<std::uint64_t>(body.data() + 8);
    return out;
}

/** @brief Decode a SAMPLE record body (16 bytes). */
[[nodiscard]] sample_record
decode_sample(std::span<const std::byte> body)
{
    check_fixed_size("SAMPLE", body);
    sample_record out{};
    out.timestamp_ns = load_le<std::uint64_t>(body.data());
    out.tid          = load_le<std::uint32_t>(body.data() + 8);
    out.leaf_node_id = load_le<std::uint32_t>(body.data() + 12);
    return out;
}

/**
 * @brief Decode a single module sub-record at the cursor.
 *
 * Fixed prefix: u64 base_va; u64 size; u64 file_offset; u32 path_len.
 * Variable tail: path bytes, no padding. Advances @p cur past the module.
 *
 * @param cur Cursor into the module-list slab; advanced past the module.
 * @param end One-past-end of the readable region.
 * @param out Destination module record.
 */
void
decode_module(const std::byte*& cur, const std::byte* end, module_info& out)
{
    const std::size_t fixed = 3 * sizeof(std::uint64_t) + sizeof(std::uint32_t);
    const auto        left  = static_cast<std::size_t>(end - cur);
    if(left < fixed)
    {
        malformed("module entry needs {} bytes, {} are left", fixed, left);
    }

    out.base_va         = load_le<std::uint64_t>(cur);
    out.size            = load_le<std::uint64_t>(cur + 8);
    out.file_offset     = load_le<std::uint64_t>(cur + 16);
    const auto path_len = load_le<std::uint32_t>(cur + 24);
    cur += fixed;

    if(static_cast<std::size_t>(end - cur) < path_len)
    {
        malformed("module path of {} bytes, {} are left", path_len,
                  static_cast<std::size_t>(end - cur));
    }

    out.path.assign(reinterpret_cast<const char*>(cur),
                    reinterpret_cast<const char*>(cur) + path_len);
    cur += path_len;
}

/**
 * @brief Decode a MAPS_INIT record body (variable length).
 *
 * Body layout: u64 wall_ns; u32 n_modules; then n_modules module
 * sub-records via decode_module().
 */
[[nodiscard]] maps_init_record
decode_maps_init(std::span<const std::byte> body)
{
    constexpr std::size_t k_prefix_bytes = sizeof(std::uint64_t) + sizeof(std::uint32_t);
    if(body.size() < k_prefix_bytes)
    {
        malformed("MAPS_INIT body is {} bytes, shorter than its {}-byte prefix",
                  body.size(), k_prefix_bytes);
    }
    maps_init_record out{};
    out.wall_ns       = load_le<std::uint64_t>(body.data());
    const auto n_mods = load_le<std::uint32_t>(body.data() + 8);

    // Each module entry is at least k_min_module_bytes.
    constexpr std::size_t k_min_module_bytes = 28;
    const std::size_t     need =
        k_prefix_bytes + (std::size_t{ n_mods } * k_min_module_bytes);
    if(need > body.size())
    {
        malformed("MAPS_INIT lists {} modules, more than its {} bytes can hold", n_mods,
                  body.size());
    }

    const std::byte* cur = body.data() + k_prefix_bytes;
    const std::byte* end = body.data() + body.size();
    out.modules.resize(n_mods);
    for(std::uint32_t i = 0; i < n_mods; ++i)
    {
        decode_module(cur, end, out.modules[i]);
    }
    if(cur != end)
    {
        malformed("MAPS_INIT has {} bytes after its last module",
                  static_cast<std::size_t>(end - cur));
    }
    return out;
}

/**
 * @brief Decode a MAPS_DELTA record body (variable length).
 *
 * Body layout: u64 wall_ns; u8 op; then exactly one module sub-record via
 * decode_module().
 */
[[nodiscard]] maps_delta_record
decode_maps_delta(std::span<const std::byte> body)
{
    const std::size_t prefix = sizeof(std::uint64_t) + sizeof(std::uint8_t);
    if(body.size() < prefix)
    {
        malformed("MAPS_DELTA body is {} bytes, shorter than its {}-byte prefix",
                  body.size(), prefix);
    }
    maps_delta_record out{};
    out.wall_ns        = load_le<std::uint64_t>(body.data());
    const auto op_byte = static_cast<std::uint8_t>(body[8]);
    out.operation      = static_cast<maps_delta_record::op>(op_byte);
    if(out.operation != maps_delta_record::op::add &&
       out.operation != maps_delta_record::op::remove)
    {
        malformed("MAPS_DELTA op {} is neither add (0) nor remove (1)", op_byte);
    }

    const std::byte* cur = body.data() + prefix;
    const std::byte* end = body.data() + body.size();
    decode_module(cur, end, out.module);
    if(cur != end)
    {
        malformed("MAPS_DELTA has {} bytes after its module",
                  static_cast<std::size_t>(end - cur));
    }
    return out;
}

/**
 * @brief Takes values off the front of a snapshot record's body.
 */
class body_cursor
{
public:
    body_cursor(std::string_view record_name, std::span<const std::byte> body) noexcept
    : m_name{ record_name }
    , m_left{ body }
    {}

    template <typename T>
    [[nodiscard]] T take()
    {
        return load_le<T>(take_bytes(sizeof(T)).data());
    }

    [[nodiscard]] std::span<const std::byte> take_bytes(std::size_t count)
    {
        if(count > m_left.size())
        {
            malformed("{} needs {} more bytes, {} are left", m_name, count,
                      m_left.size());
        }
        const auto taken = m_left.first(count);
        m_left           = m_left.subspan(count);
        return taken;
    }

    [[nodiscard]] std::uint32_t take_stack_size()
    {
        const auto size = take<std::uint32_t>();
        if(size > k_snapshot_stack_bytes)
        {
            malformed("{} has a stack of {} bytes, more than {}", m_name, size,
                      k_snapshot_stack_bytes);
        }
        return size;
    }

    [[nodiscard]] bool is_empty() const noexcept { return m_left.empty(); }

    void check_end() const
    {
        if(!m_left.empty())
        {
            malformed("{} has {} bytes after its end", m_name, m_left.size());
        }
    }

private:
    std::string_view           m_name;
    std::span<const std::byte> m_left;
};

}  // namespace

void
reader::feed(std::span<const std::byte> unit, record_handler_interface& handler)
{
    if(unit.size() < k_chunk_header_bytes)
    {
        malformed("unit of {} bytes is shorter than its {}-byte chunk header",
                  unit.size(), k_chunk_header_bytes);
    }
    // The writer numbers chunks 0, 1, 2, ... and stops at its first sink error, so a
    // chunk out of sequence means damage.
    const auto chunk_seq = load_le<std::uint64_t>(unit.data());
    if(chunk_seq != m_next_seq)
    {
        malformed("chunk {} out of sequence, expected {}", chunk_seq, m_next_seq);
    }
    ++m_next_seq;

    // The body ends exactly after its last record.
    const auto  body = unit.subspan(k_chunk_header_bytes);
    std::size_t pos  = 0;
    while(pos < body.size())
    {
        const std::size_t left = body.size() - pos;
        if(left < k_record_header_bytes)
        {
            malformed("{} bytes after the last record, too few for a record header",
                      left);
        }
        const auto        type_byte = static_cast<std::uint8_t>(body[pos]);
        const auto        body_size = load_le<std::uint16_t>(body.data() + pos + 1);
        const std::size_t body_off  = pos + k_record_header_bytes;
        if(body_off + body_size > body.size())
        {
            malformed("record of type {} with a {}-byte body runs past the chunk end "
                      "({} bytes left)",
                      type_byte, body_size, body.size() - body_off);
        }

        dispatch(type_byte, body.subspan(body_off, body_size), handler);
        pos = body_off + body_size;
    }
}

void
reader::dispatch(std::uint8_t type_byte, std::span<const std::byte> body,
                 record_handler_interface& handler)
{
    switch(static_cast<record_type>(type_byte))
    {
        case record_type::new_node:
        {
            const auto rec      = decode_new_node(body);
            const auto expected = static_cast<std::uint64_t>(m_nodes.size()) + 1;
            if(rec.node_id != expected)
            {
                malformed("NEW_NODE id {} out of sequence, expected {}", rec.node_id,
                          expected);
            }
            if(rec.parent_id >= rec.node_id)
            {
                malformed("NEW_NODE id {} has parent {}, which is not below it",
                          rec.node_id, rec.parent_id);
            }
            m_nodes.push_back(node{ .parent_id = rec.parent_id, .ip = rec.ip });
            return;
        }
        case record_type::sample:
        {
            const auto rec = decode_sample(body);
            if(!is_node(rec.leaf_node_id))
            {
                malformed("SAMPLE leaf {} is not a known node (nodes 1 to {})",
                          rec.leaf_node_id, m_nodes.size());
            }
            handler.on_sample(rec);
            return;
        }
        case record_type::maps_init: handler.on_maps_init(decode_maps_init(body)); return;
        case record_type::maps_delta:
            handler.on_maps_delta(decode_maps_delta(body));
            return;
        case record_type::snapshot_full: apply_full(body, handler); return;
        case record_type::snapshot_delta: apply_delta(body, handler); return;
        case record_type::snapshot_repeat: apply_repeat(body, handler); return;
        default: malformed("unknown record type {}", type_byte);
    }
}

void
reader::apply_full(std::span<const std::byte> body, record_handler_interface& handler)
{
    auto       cursor       = body_cursor{ "SNAPSHOT_FULL", body };
    const auto timestamp_ns = cursor.take<std::uint64_t>();
    const auto tid          = cursor.take<std::uint32_t>();
    const auto stack_size   = cursor.take_stack_size();

    auto& window = m_windows[tid];
    for(auto& reg : window.regs)
    {
        reg = cursor.take<std::uint64_t>();
    }
    const auto stack = cursor.take_bytes(stack_size);
    cursor.check_end();

    const auto addr   = window.regs[k_perf_slot_rsp];
    window.is_set     = true;
    window.stack_size = stack_size;
    window.words      = word_range{ addr, stack_size };
    const auto head   = window.words.begin - addr;
    const auto words  = window.words.end - window.words.begin;
    window.put(window.words.begin, stack.data() + head, words);
    hand_over(window, timestamp_ns, tid, stack.first(head), stack.subspan(head + words),
              handler);
}

void
reader::apply_delta(std::span<const std::byte> body, record_handler_interface& handler)
{
    auto       cursor       = body_cursor{ "SNAPSHOT_DELTA", body };
    const auto timestamp_ns = cursor.take<std::uint64_t>();
    const auto tid          = cursor.take<std::uint32_t>();
    const auto stack_size   = cursor.take_stack_size();
    const auto reg_mask     = cursor.take<std::uint32_t>();
    auto&      window       = known_window(tid, "SNAPSHOT_DELTA");
    if((reg_mask >> k_snapshot_reg_count) != 0)
    {
        malformed("SNAPSHOT_DELTA register mask {:#x} names more than {} registers",
                  reg_mask, k_snapshot_reg_count);
    }
    for(std::uint32_t left = reg_mask; left != 0; left &= left - 1)
    {
        window.regs[static_cast<std::size_t>(std::countr_zero(left))] =
            cursor.take<std::uint64_t>();
    }

    const auto addr     = window.regs[k_perf_slot_rsp];
    const auto previous = window.words;
    const auto words    = word_range{ addr, stack_size };
    const auto head     = cursor.take_bytes(words.begin - addr);
    const auto tail     = cursor.take_bytes(addr + stack_size - words.end);

    // The words before `known` are either in a run or were in the previous stack.
    auto       known       = words.begin;
    const auto check_known = [&previous, tid](std::uint64_t begin, std::uint64_t end) {
        if(begin < end && (begin < previous.begin || end > previous.end))
        {
            malformed("SNAPSHOT_DELTA of thread {} leaves words of its stack out", tid);
        }
    };
    while(!cursor.is_empty())
    {
        const std::uint64_t index = cursor.take<std::uint16_t>();
        const std::uint64_t count = cursor.take<std::uint16_t>();
        const auto          begin = words.begin + (index * word_range::k_word);
        const auto          end   = begin + (count * word_range::k_word);
        if(count == 0 || begin < known || end > words.end)
        {
            malformed("SNAPSHOT_DELTA run of {} words at {} is out of order or outside "
                      "the stack of {} bytes",
                      count, index, stack_size);
        }
        check_known(known, begin);
        window.put(begin, cursor.take_bytes(end - begin).data(), end - begin);
        known = end;
    }
    check_known(known, words.end);

    window.stack_size = stack_size;
    window.words      = words;
    hand_over(window, timestamp_ns, tid, head, tail, handler);
}

void
reader::apply_repeat(std::span<const std::byte> body, record_handler_interface& handler)
{
    auto       cursor       = body_cursor{ "SNAPSHOT_REPEAT", body };
    const auto timestamp_ns = cursor.take<std::uint64_t>();
    const auto tid          = cursor.take<std::uint32_t>();
    cursor.check_end();
    auto& window = known_window(tid, "SNAPSHOT_REPEAT");
    if(window.words.end - window.words.begin != window.stack_size)
    {
        malformed("SNAPSHOT_REPEAT of thread {} after a stack of {} bytes that is not "
                  "whole words",
                  tid, window.stack_size);
    }
    hand_over(window, timestamp_ns, tid, {}, {}, handler);
}

snapshot_window&
reader::known_window(std::uint32_t tid, std::string_view record_name)
{
    const auto found = m_windows.find(tid);
    if(found == m_windows.end())
    {
        malformed("{} of thread {}, which has no snapshot before it", record_name, tid);
    }
    return found->second;
}

void
reader::hand_over(snapshot_window& window, std::uint64_t timestamp_ns, std::uint32_t tid,
                  std::span<const std::byte> head, std::span<const std::byte> tail,
                  record_handler_interface& handler)
{
    m_stack.resize(window.stack_size);
    std::ranges::copy(head, m_stack.begin());
    window.get(window.words.begin, m_stack.data() + head.size(),
               window.words.end - window.words.begin);
    std::ranges::copy(tail, m_stack.end() - static_cast<std::ptrdiff_t>(tail.size()));
    handler.on_snapshot(snapshot_record{ .timestamp_ns = timestamp_ns,
                                         .tid          = tid,
                                         .regs         = window.regs,
                                         .stack_addr   = window.regs[k_perf_slot_rsp],
                                         .stack        = m_stack });
}

bool
reader::is_node(std::uint32_t node_id) const noexcept
{
    return node_id >= 1 && node_id <= m_nodes.size();
}

std::vector<std::uint64_t>
reader::resolve_stack(std::uint32_t leaf_id) const
{
    if(!is_node(leaf_id))
    {
        throw std::logic_error(
            fmt::format("call-stack reader: resolve_stack({}) with {} known nodes",
                        leaf_id, m_nodes.size()));
    }

    // Every parent id is below its node's id, so the walk reaches the root.
    std::vector<std::uint64_t> out;
    for(std::uint32_t cur = leaf_id; cur != 0;)
    {
        const auto& current = m_nodes[cur - 1];
        out.push_back(current.ip);
        cur = current.parent_id;
    }
    return out;
}

}  // namespace rocprofsys::services::callstack
