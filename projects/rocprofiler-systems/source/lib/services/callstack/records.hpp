// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file records.hpp
 * @brief On-wire record types for the call-stack wire format
 *        (consumed by sampling).
 *
 * chunk_framer writes these; reader reconstructs them. The records are
 * serialized field-by-field, little-endian. The bodies of the snapshot
 * records are in snapshot_codec.hpp.
 */

#include <array>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

namespace rocprofsys::services::callstack
{

// NOLINTBEGIN(readability-identifier-naming): codebase uses lowercase enum
//   constants project-wide; the .clang-tidy EnumConstantCase rule defaults
//   to UPPER_CASE.
/**
 * @brief Type tag for every record body.
 *
 * Codes match the u8 in the per-record header on the wire.
 */
enum class record_type : std::uint8_t
{
    invalid    = 0x00,
    maps_init  = 0x04,
    maps_delta = 0x05,
    // Raw snapshots, unwound in post-processing (snapshot_codec.hpp).
    snapshot_full   = 0x06,
    snapshot_delta  = 0x07,
    snapshot_repeat = 0x08,
};
// NOLINTEND(readability-identifier-naming)

// ----- variable-size record bodies ------------------------------------------
//
// These own heap storage; sizeof is implementation-defined and intentionally
// not asserted. chunk_framer serializes them field-by-field.

/**
 * @brief One loaded module observed by dl_module_watcher.
 *
 * Wire form is
 *   u64 base_va, u64 size, u64 file_offset, u32 path_len, u8 path[]
 * with no padding.
 */
struct module_info
{
    /** Runtime start address of the first executable mapping (page-aligned). */
    std::uint64_t base_va = 0;
    /** Span (in bytes) covered by the module's executable mappings. */
    std::uint64_t size = 0;
    /** ELF file offset backing @c base_va. */
    std::uint64_t file_offset = 0;
    /** Absolute filesystem path of the backing ELF. */
    std::string path;
};

/** @brief MAPS_INIT: full module list at session start. */
struct maps_init_record
{
    /** Timestamp of the snapshot in nanoseconds of the sampler's clock. */
    std::uint64_t wall_ns = 0;
    /** All executable modules loaded at session start. */
    std::vector<module_info> modules;
};

/** @brief MAPS_DELTA: one module added or removed mid-stream. */
struct maps_delta_record
{
    // NOLINTBEGIN(readability-identifier-naming): lowercase enum constants
    //   match the project-wide convention.
    /** Wire encoding: 0 = add, 1 = remove. */
    enum class op : std::uint8_t
    {
        add    = 0,
        remove = 1,
    };
    // NOLINTEND(readability-identifier-naming)

    /** Timestamp of the delta event in nanoseconds of the sampler's clock. */
    std::uint64_t wall_ns = 0;
    /** Whether the module was added or removed. */
    op operation = op::add;
    /** Module affected by the delta. */
    module_info module;
};

/** @brief Sum type holding any record body. */
using record_variant = std::variant<maps_init_record, maps_delta_record>;

/**
 * @brief Return the type tag for the active alternative of @p variant.
 * @param variant Record union to inspect.
 * @return The record_type tag corresponding to the active alternative.
 */
[[nodiscard]] constexpr record_type
type_of(const record_variant& variant) noexcept
{
    // Indexed by variant index in declaration order of `record_variant`.
    constexpr std::array<record_type, 2> k_tags = {
        record_type::maps_init,
        record_type::maps_delta,
    };
    return k_tags[variant.index()];
}

// ----- on-disk framing (packed: layout matches the wire byte-for-byte) ------

#pragma pack(push, 1)

/** @brief Chunk header. Precedes every chunk body; the body runs to the end of the unit.
 */
struct chunk_header
{
    /** Chunk sequence number: 0, 1, 2, ... in the order the writer emits chunks. */
    std::uint64_t chunk_seq;
};
static_assert(sizeof(chunk_header) == sizeof(std::uint64_t),
              "chunk_header must be 8 bytes");

#pragma pack(pop)

}  // namespace rocprofsys::services::callstack
