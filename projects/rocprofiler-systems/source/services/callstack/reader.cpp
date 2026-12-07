// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/**
 * @file reader.cpp
 * @brief Implementation of rocprofsys::callstack::reader.
 *
 * Each feed() gets one whole unit: an 8-byte chunk_seq and the chunk's
 * records, exactly as one sink call wrote them. A malformed unit throws
 * std::runtime_error. Internally split into three collaborators in the
 * anonymous namespace below:
 *
 *   * chunk_assembler: checks the chunk sequence, hands the body on.
 *   * record_walker:   walks one chunk body, decodes each record,
 *     dispatches to the host event_fn (and updates the trie).
 *   * trie_resolver:   stores NEW_NODE -> trie entries and walks a
 *     leaf_id back to a frame array on demand.
 */

#include "services/callstack/reader.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

static_assert(std::endian::native == std::endian::little,
              "cpu_snap wire format is little-endian only");

#include <cpu_snap/core/records.hpp>
#include <cpu_snap/core/types.hpp>

namespace rocprofsys::callstack
{

// The wire records stay in cpu-snap until they move here (L1).
using ::cpu_snap::core::chunk_header;
using ::cpu_snap::core::event_fn;
using ::cpu_snap::core::maps_delta_record;
using ::cpu_snap::core::maps_init_record;
using ::cpu_snap::core::module_info;
using ::cpu_snap::core::new_node_record;
using ::cpu_snap::core::record_type;
using ::cpu_snap::core::record_variant;
using ::cpu_snap::core::sample_record;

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
malformed(std::format_string<Args...> format, Args&&... args)
{
    throw std::runtime_error("call-stack stream: " +
                             std::format(format, std::forward<Args>(args)...));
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
 * @brief NEW_NODE trie: stores parent_id + ip per node_id and
 *        resolves leaf_id back to an innermost-first frame array.
 */
class trie_resolver
{
public:
    /**
     * @brief Add a node. The writer sends ids 1, 2, 3, ... in order, each after its
     *        parent; anything else is malformed.
     */
    void insert(const new_node_record& rec)
    {
        const auto expected = static_cast<std::uint64_t>(m_trie.size()) + 1;
        if(rec.node_id != expected)
        {
            malformed("NEW_NODE id {} out of sequence, expected {}", rec.node_id,
                      expected);
        }
        if(rec.parent_id >= rec.node_id)
        {
            malformed("NEW_NODE id {} has parent {}, which is not below it", rec.node_id,
                      rec.parent_id);
        }
        m_trie.emplace(rec.node_id, entry{ rec.parent_id, rec.ip });
    }

    /** @return Whether @p node_id is a node received so far (ids 1 to size()). */
    [[nodiscard]] bool contains(std::uint32_t node_id) const noexcept
    {
        return node_id >= 1 && node_id <= m_trie.size();
    }

    [[nodiscard]] std::size_t size() const noexcept { return m_trie.size(); }

    [[nodiscard]] std::vector<std::uint64_t> resolve(std::uint32_t leaf_id) const
    {
        if(!contains(leaf_id))
        {
            throw std::logic_error(
                std::format("call-stack reader: resolve_stack({}) with {} known nodes",
                            leaf_id, m_trie.size()));
        }

        // Defensive; insert() already prevents cycles.
        constexpr std::size_t k_max_depth = 4096;

        std::vector<std::uint64_t> out;
        std::uint32_t              cur = leaf_id;
        for(std::size_t depth = 0; cur != 0; ++depth)
        {
            if(depth >= k_max_depth) return {};
            // Every id below a known id is known.
            const auto& node = m_trie.at(cur);
            out.push_back(node.ip);
            cur = node.parent_id;
        }
        return out;
    }

private:
    struct entry
    {
        std::uint32_t parent_id = 0;
        std::uint64_t ip        = 0;
    };
    std::unordered_map<std::uint32_t, entry> m_trie;
};

/**
 * @brief Walks one chunk body, decoding + dispatching each record.
 *        NEW_NODE updates flow into the supplied trie; every emitted
 *        record flows into the supplied event sink.
 */
class record_walker
{
public:
    using emit_fn = std::function<void(const record_variant&)>;

    record_walker(trie_resolver& trie, emit_fn emit) noexcept
    : m_trie{ &trie }
    , m_emit{ std::move(emit) }
    {}

    /** @brief Walk @p body; it must end exactly after its last record. */
    void walk_chunk(std::span<const std::byte> body)
    {
        std::size_t pos = 0;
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

            dispatch_record(type_byte, body.subspan(body_off, body_size));
            pos = body_off + body_size;
        }
    }

private:
    void dispatch_record(std::uint8_t type_byte, std::span<const std::byte> body)
    {
        switch(static_cast<record_type>(type_byte))
        {
            case record_type::new_node:
            {
                const auto rec = decode_new_node(body);
                m_trie->insert(rec);
                m_emit(rec);
                return;
            }
            case record_type::sample:
            {
                const auto rec = decode_sample(body);
                if(!m_trie->contains(rec.leaf_node_id))
                {
                    malformed("SAMPLE leaf {} is not a known node (nodes 1 to {})",
                              rec.leaf_node_id, m_trie->size());
                }
                m_emit(rec);
                return;
            }
            case record_type::maps_init: m_emit(decode_maps_init(body)); return;
            case record_type::maps_delta: m_emit(decode_maps_delta(body)); return;
            default: malformed("unknown record type {}", type_byte);
        }
    }

    trie_resolver* m_trie;
    emit_fn        m_emit;
};

/**
 * @brief Checks the chunk sequence of each unit and hands its body on.
 *
 * The writer numbers chunks 0, 1, 2, ... and stops at its first sink error, so a
 * chunk out of sequence means damage.
 */
class chunk_assembler
{
public:
    using on_chunk_fn = std::function<void(std::span<const std::byte>)>;

    explicit chunk_assembler(on_chunk_fn on_chunk) noexcept
    : m_on_chunk{ std::move(on_chunk) }
    {}

    void feed(std::span<const std::byte> unit)
    {
        if(unit.size() < k_chunk_header_bytes)
        {
            malformed("unit of {} bytes is shorter than its {}-byte chunk header",
                      unit.size(), k_chunk_header_bytes);
        }
        const auto chunk_seq = load_le<std::uint64_t>(unit.data());
        if(chunk_seq != m_next_seq)
        {
            malformed("chunk {} out of sequence, expected {}", chunk_seq, m_next_seq);
        }
        ++m_next_seq;
        m_on_chunk(unit.subspan(k_chunk_header_bytes));
    }

private:
    on_chunk_fn   m_on_chunk;
    std::uint64_t m_next_seq = 0;
};

}  // namespace

struct reader::impl
{
    trie_resolver   trie;
    event_fn        cb;
    record_walker   walker;
    chunk_assembler assembler;

    impl()
    : walker{ trie, [this](const record_variant& rec) { emit(rec); } }
    , assembler{ [this](std::span<const std::byte> body) { walker.walk_chunk(body); } }
    {}

    void on_event(event_fn fn) { cb = std::move(fn); }

    // The callback's exceptions reach the caller of feed() (decision 4).
    void emit(const record_variant& rec)
    {
        if(cb)
        {
            cb(rec);
        }
    }

    void feed(std::span<const std::byte> unit) { assembler.feed(unit); }

    [[nodiscard]] std::vector<std::uint64_t> resolve_stack(std::uint32_t leaf_id) const
    {
        return trie.resolve(leaf_id);
    }
};

reader::reader()
: m_impl(std::make_unique<impl>())
{}

reader::~reader() = default;

void
reader::on_event(event_fn fn)
{
    m_impl->on_event(std::move(fn));
}

void
reader::feed(std::span<const std::byte> unit)
{
    m_impl->feed(unit);
}

std::vector<std::uint64_t>
reader::resolve_stack(std::uint32_t leaf_id) const
{
    return m_impl->resolve_stack(leaf_id);
}

}  // namespace rocprofsys::callstack
