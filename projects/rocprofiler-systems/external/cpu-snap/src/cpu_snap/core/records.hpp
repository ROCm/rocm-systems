#pragma once

/**
 * @file records.hpp
 * @brief On-wire record types for the cpu_snap wire format
 *        (consumed by sampling).
 *
 * chunk_framer writes these; reader reconstructs them. Variable-size
 * records are serialized field-by-field; fixed-size POD records may
 * be emitted by direct memcpy (still subject to little-endian wire
 * order).
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

namespace cpu_snap::core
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
    new_node   = 0x01,
    sample     = 0x02,
    maps_init  = 0x04,
    maps_delta = 0x05,
};
// NOLINTEND(readability-identifier-naming)

// ----- fixed-size record bodies (16 B each, natural alignment) --------------
//
// These are POD with natural alignment. They are NOT packed: chunk_framer
// emits them field-by-field so on-disk layout is independent of struct
// padding. static_assert on sizeof guards against an accidental field
// reorder that would silently change the in-memory layout assumed by
// downstream component tests.

/**
 * @brief NEW_NODE: declares a trie node before any SAMPLE references it.
 *
 * @note `node_id` 0 is reserved for the trie root; the first emitted
 *       node has id 1. `parent_id == 0` means the node is a child of
 *       the root.
 */
struct new_node_record
{
    /** Id assigned to the new trie node. Strictly positive (0 = root). */
    std::uint32_t node_id   = 0;
    /** Id of the parent trie node. 0 = root. */
    std::uint32_t parent_id = 0;
    /** Instruction pointer represented by this frame. */
    std::uint64_t ip        = 0;
};
static_assert(sizeof(new_node_record) == 16, "new_node_record body must be 16 bytes");

/**
 * @brief SAMPLE: one captured stack collapsed to its leaf trie node.
 */
struct sample_record
{
    /** Sample timestamp in nanoseconds of the sampler's clock (sampler::config::clock). */
    std::uint64_t timestamp_ns = 0;
    /** Linux tid of the sampled thread. */
    std::uint32_t tid          = 0;
    /** Trie node id of the innermost (leaf) frame of the captured stack. */
    std::uint32_t leaf_node_id = 0;
};
static_assert(sizeof(sample_record) == 16, "sample_record body must be 16 bytes");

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
    std::uint64_t             base_va     = 0;
    /** Span (in bytes) covered by the module's executable mappings. */
    std::uint64_t             size        = 0;
    /** ELF file offset backing @c base_va. */
    std::uint64_t             file_offset = 0;
    /** Absolute filesystem path of the backing ELF. */
    std::string               path;
};

/** @brief MAPS_INIT: full module list at session start. */
struct maps_init_record
{
    /** Timestamp of the snapshot in nanoseconds of the sampler's clock. */
    std::uint64_t            wall_ns = 0;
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
    std::uint64_t wall_ns   = 0;
    /** Whether the module was added or removed. */
    op            operation = op::add;
    /** Module affected by the delta. */
    module_info   module;
};

/** @brief Sum type holding any record body. */
using record_variant =
    std::variant<new_node_record, sample_record, maps_init_record, maps_delta_record>;

/**
 * @brief Return the type tag for the active alternative of @p variant.
 * @param variant Record union to inspect.
 * @return The record_type tag corresponding to the active alternative.
 */
[[nodiscard]] constexpr record_type
type_of(const record_variant& variant) noexcept
{
    // Indexed by variant index in declaration order of `record_variant`.
    constexpr std::array<record_type, 4> tags = {
        record_type::new_node,
        record_type::sample,
        record_type::maps_init,
        record_type::maps_delta,
    };
    return tags[variant.index()];
}

// ----- on-disk framing (packed: layout matches the wire byte-for-byte) ------

#pragma pack(push, 1)

/** @brief Chunk header. Precedes every chunk body. */
struct chunk_header
{
    /** ASCII magic 'CH'. */
    std::array<char, 2> magic;
    /** Chunk-header version (currently 0). */
    std::uint16_t       version;
    /** Unpadded length of the records body that follows, in bytes. */
    std::uint32_t       records_byte_count;
    /** Monotonic chunk sequence number; gaps signal dropped chunks. */
    std::uint64_t       chunk_seq;
};
static_assert(sizeof(chunk_header) == 16, "chunk_header must be 16 bytes");

#pragma pack(pop)

}  // namespace cpu_snap::core
