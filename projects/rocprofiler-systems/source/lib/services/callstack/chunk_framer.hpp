// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file chunk_framer.hpp
 * @brief Serializes record_variant values into 1-MiB-target chunks per
 *        the v1 wire format and hands each completed chunk
 *        to a host-supplied sink_fn.
 *
 * Each emission is one chunk of [chunk_header | records body] (no
 * footer, no checksum).
 *
 * Layout invariants:
 *   * Records never span a chunk: if appending the next record would
 *     overflow chunk_bytes, the current chunk is sealed and a new one
 *     started first.
 *   * Each record is [u8 type | u16 body_size | body], with no padding.
 *   * The chunk header is only chunk_seq; one sink call carries one
 *     whole chunk, so the body runs to the end of the emitted bytes.
 *
 * Threading: not reentrant. Sink callbacks are invoked synchronously
 * from inside write() / flush(). An exception thrown by the sink
 * propagates to the caller; after it the stream is incomplete and
 * nothing more may be written.
 *
 * Little-endian native only.
 */

#include "services/callstack/records.hpp"
#include "services/callstack/types.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

namespace rocprofsys::services::callstack
{

static_assert(std::endian::native == std::endian::little,
              "sampling wire format is little-endian; this build assumes a "
              "little-endian host");

// NOLINTBEGIN(readability-identifier-naming): codebase k_*-prefix convention
// k_default_chunk_bytes lives in types.hpp so that public headers
// (sampling) can default their configs to it without pulling this
// header's heavy transitive include set.

/** @brief Wire size of a record header: u8 type, u16 body_size. */
inline constexpr std::uint32_t k_record_header_bytes = 3;

/** @brief Tightest body the framer can accommodate (must hold one record header). */
inline constexpr std::uint32_t k_min_chunk_bytes =
    sizeof(chunk_header) + k_record_header_bytes;

/** @brief u16 record body_size limit. */
inline constexpr std::uint32_t k_max_record_body_bytes = 0xFFFFU;
// NOLINTEND(readability-identifier-naming)

/**
 * @brief Serializes records into framed chunks and emits each completed
 *        chunk via a host-supplied sink callback.
 *
 * See file header for invariants.
 *
 * @note The chunk buffer is held inline as an alignas(64) std::array of
 *       k_default_chunk_bytes (1 MiB), so a chunk_framer instance is
 *       roughly 1 MiB in size. The class is one-per-streaming_pipeline
 *       (i.e. one-per-sampler), so total footprint at the design
 *       scale of one sampler per process is negligible. Avoid creating
 *       chunk_framer objects on a small thread stack; prefer heap or
 *       data-segment allocation if you cannot rely on a generous main
 *       stack (e.g. inside a test with a thread-stack-size limit).
 */
class chunk_framer
{
public:
    /** @brief Construction parameters. */
    struct config
    {
        /** Soft flush threshold in bytes; defaults to k_default_chunk_bytes (1 MiB). */
        std::uint32_t chunk_bytes = k_default_chunk_bytes;
    };

    /**
     * @brief Construct a framer that will emit through @p sink.
     * @param cfg  Chunk-size target. cfg.chunk_bytes
     *             acts as a soft flush threshold and must be in the
     *             closed range [k_min_chunk_bytes, k_default_chunk_bytes];
     *             the underlying buffer is always sized at
     *             k_default_chunk_bytes (1 MiB).
     * @param sink Host callback invoked once per completed chunk. Must
     *             not be null.
     * @throws std::invalid_argument if sink is null, chunk_bytes is
     *         below k_min_chunk_bytes, or chunk_bytes exceeds
     *         k_default_chunk_bytes.
     */
    chunk_framer(config cfg, sink_fn sink)
    : m_cfg(std::move(cfg))
    , m_sink(std::move(sink))
    {
        if(!m_sink)
        {
            throw std::invalid_argument("chunk_framer: sink_fn must not be null");
        }
        if(m_cfg.chunk_bytes < k_min_chunk_bytes)
        {
            throw std::invalid_argument(
                "chunk_framer: chunk_bytes too small for header + footer");
        }
        if(m_cfg.chunk_bytes > k_default_chunk_bytes)
        {
            throw std::invalid_argument(
                "chunk_framer: chunk_bytes exceeds inline buffer capacity");
        }
    }

    ~chunk_framer() = default;

    chunk_framer(const chunk_framer&)            = delete;
    chunk_framer& operator=(const chunk_framer&) = delete;
    chunk_framer(chunk_framer&&)                 = delete;
    chunk_framer& operator=(chunk_framer&&)      = delete;

    /**
     * @brief Open the first chunk.
     *
     * Must be called exactly once before write().
     * @throws std::logic_error if called more than once.
     */
    void start()
    {
        if(m_started)
        {
            throw std::logic_error("chunk_framer::start called twice");
        }
        m_started = true;
        open_chunk();
    }

    /**
     * @brief Append one record.
     *
     * Flushes the current chunk first if the encoded record would not fit.
     * @param rec Record to append.
     * @throws std::logic_error if called before start() or after a
     *         second start().
     * @throws std::runtime_error if the encoded record body exceeds
     *         k_max_record_body_bytes (u16 limit) or, somehow, exceeds
     *         the configured chunk capacity.
     * @throws Whatever the sink throws when a full chunk is emitted.
     */
    void write(const record_variant& rec)
    {
        if(!m_started)
        {
            throw std::logic_error("chunk_framer::write called before start()");
        }

        const std::uint32_t body_size = encoded_body_size(rec);
        make_room_for(body_size);
        write_record(rec, body_size);
    }

    /**
     * @brief Append one record whose body is already encoded.
     * @throws As write().
     */
    void write_encoded(record_type type, std::span<const std::byte> encoded)
    {
        if(!m_started)
        {
            throw std::logic_error("chunk_framer::write_encoded called before start()");
        }

        const auto body_size = static_cast<std::uint32_t>(encoded.size());
        make_room_for(body_size);
        std::byte* cur = m_chunk_buf.data() + m_chunk_pos;
        put(cur, static_cast<std::uint8_t>(type));
        put(cur, static_cast<std::uint16_t>(body_size));
        put_bytes(cur, encoded.data(), encoded.size());
        m_chunk_pos += k_record_header_bytes + body_size;
    }

private:
    // Emits the current chunk first if the record does not fit into it.
    void make_room_for(std::uint32_t body_size)
    {
        if(body_size > k_max_record_body_bytes)
        {
            throw std::runtime_error("chunk_framer: record body exceeds u16 limit");
        }

        const std::uint32_t record_total = k_record_header_bytes + body_size;
        if(static_cast<std::uint32_t>(m_chunk_pos) + record_total > m_cfg.chunk_bytes)
        {
            seal_and_emit_chunk();
            open_chunk();
            if(sizeof(chunk_header) + record_total > m_cfg.chunk_bytes)
            {
                throw std::runtime_error(
                    "chunk_framer: single record larger than chunk capacity");
            }
        }
    }

public:
    /**
     * @brief Append a module snapshot, split across as many MAPS_INIT
     *        records as needed to respect the u16 body limit.
     *
     * Readers apply each MAPS_INIT additively, so the split is lossless.
     * An empty snapshot is still written as one record.
     */
    void write_split(const maps_init_record& rec)
    {
        constexpr std::uint32_t fixed = sizeof(std::uint64_t) + sizeof(std::uint32_t);

        maps_init_record part;
        part.wall_ns       = rec.wall_ns;
        std::uint32_t size = fixed;
        for(const auto& mod : rec.modules)
        {
            const std::uint32_t mod_size = module_size_on_wire(mod);
            if(!part.modules.empty() && size + mod_size > k_max_record_body_bytes)
            {
                write(part);
                part.modules.clear();
                size = fixed;
            }
            part.modules.push_back(mod);
            size += mod_size;
        }
        write(part);
    }

    /** @brief Force-emit any partial chunk. Safe to call multiple times. */
    void flush()
    {
        if(!m_started)
        {
            return;
        }
        if(m_chunk_pos > sizeof(chunk_header))
        {
            seal_and_emit_chunk();
            open_chunk();
        }
    }

private:
    void emit_to_sink(std::span<const std::byte> bytes) { m_sink(bytes); }

    void open_chunk() noexcept
    {
        // Reserve the chunk_header slot at offset 0; the bytes are
        // filled in by seal_and_emit_chunk() so record offsets are
        // body-relative.
        m_chunk_pos = sizeof(chunk_header);
    }

    void seal_and_emit_chunk()
    {
        chunk_header hdr{};
        hdr.chunk_seq = m_chunk_seq++;
        std::memcpy(m_chunk_buf.data(), &hdr, sizeof(hdr));

        emit_to_sink(std::span<const std::byte>(m_chunk_buf.data(), m_chunk_pos));
    }

    // ---- per-record encoding ----------------------------------------------

    void write_record(const record_variant& rec, std::uint32_t body_size)
    {
        // Caller (write()) guarantees the record fits within the soft cap,
        // which is itself <= the inline buffer capacity.
        std::byte* cur = m_chunk_buf.data() + m_chunk_pos;
        put(cur, static_cast<std::uint8_t>(type_of(rec)));
        put(cur, static_cast<std::uint16_t>(body_size));
        m_chunk_pos += k_record_header_bytes;

        std::byte* body = m_chunk_buf.data() + m_chunk_pos;
        std::visit([&](const auto& body_rec) { encode_body(body, body_rec); }, rec);
        m_chunk_pos += body_size;
    }

    // std::visit can theoretically throw bad_variant_access; record_variant is
    // constructed only by the framer and never reaches a valueless_by_exception
    // state on the hot path, so the noexcept declaration is sound.
    // NOLINTNEXTLINE(bugprone-exception-escape)
    static std::uint32_t encoded_body_size(const record_variant& rec) noexcept
    {
        return std::visit(
            [](const auto& body_rec) -> std::uint32_t { return body_size_of(body_rec); },
            rec);
    }

    // ---- body sizes --------------------------------------------------------

    static std::uint32_t body_size_of(const new_node_record& /*unused*/) noexcept
    {
        return 16;
    }
    static std::uint32_t body_size_of(const sample_record& /*unused*/) noexcept
    {
        return 16;
    }
    static std::uint32_t module_size_on_wire(const module_info& mod) noexcept
    {
        const std::uint32_t fixed = 3 * sizeof(std::uint64_t) + sizeof(std::uint32_t);
        return fixed + static_cast<std::uint32_t>(mod.path.size());
    }

    static std::uint32_t body_size_of(const maps_init_record& rec) noexcept
    {
        std::uint32_t total = sizeof(std::uint64_t) + sizeof(std::uint32_t);
        for(const auto& mod : rec.modules)
        {
            total += module_size_on_wire(mod);
        }
        return total;
    }

    static std::uint32_t body_size_of(const maps_delta_record& rec) noexcept
    {
        const std::uint32_t prefix =
            sizeof(std::uint64_t) + sizeof(std::uint8_t);  // wall_ns, op
        return prefix + module_size_on_wire(rec.module);
    }

    // ---- body encoders (little-endian; cursor advances per field) ----------

    template <typename T>
    static void put(std::byte*& cur, T value) noexcept
    {
        static_assert(std::is_trivially_copyable_v<T>);
        std::memcpy(cur, &value, sizeof(T));
        cur += sizeof(T);
    }

    static void put_bytes(std::byte*& cur, const void* src, std::size_t n) noexcept
    {
        if(n > 0)
        {
            std::memcpy(cur, src, n);
            cur += n;
        }
    }

    static void encode_body(std::byte* body, const new_node_record& rec) noexcept
    {
        put(body, rec.node_id);
        put(body, rec.parent_id);
        put(body, rec.ip);
    }

    static void encode_body(std::byte* body, const sample_record& rec) noexcept
    {
        put(body, rec.timestamp_ns);
        put(body, rec.tid);
        put(body, rec.leaf_node_id);
    }

    static void encode_module(std::byte*& body, const module_info& mod) noexcept
    {
        put(body, mod.base_va);
        put(body, mod.size);
        put(body, mod.file_offset);
        put(body, static_cast<std::uint32_t>(mod.path.size()));
        put_bytes(body, mod.path.data(), mod.path.size());
    }

    static void encode_body(std::byte* body, const maps_init_record& rec) noexcept
    {
        put(body, rec.wall_ns);
        put(body, static_cast<std::uint32_t>(rec.modules.size()));
        for(const auto& mod : rec.modules)
        {
            encode_module(body, mod);
        }
    }

    static void encode_body(std::byte* body, const maps_delta_record& rec) noexcept
    {
        put(body, rec.wall_ns);
        put(body, static_cast<std::uint8_t>(rec.operation));
        encode_module(body, rec.module);
    }

    // ---- state -------------------------------------------------------------

    config        m_cfg;
    sink_fn       m_sink;
    std::uint64_t m_chunk_seq = 0;
    std::size_t   m_chunk_pos = 0;
    bool          m_started   = false;
    /**
     * Inline 1 MiB chunk buffer, aligned to a cache line. Sized to hold
     * one full chunk (chunk_header + records body). The
     * cursor m_chunk_pos tracks the current write offset; it resets to
     * sizeof(chunk_header) after each sink flush via open_chunk().
     */
    alignas(64) std::array<std::byte, k_default_chunk_bytes> m_chunk_buf{};
};

}  // namespace rocprofsys::services::callstack
