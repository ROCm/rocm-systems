// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file module_map.hpp
 * @brief Time-aware loaded-module lookup built from MAPS_INIT / MAPS_DELTA
 *        records.
 *
 * A capture's module layout can change mid-stream (dlopen/dlclose), so a
 * sample must be resolved against the layout valid AT ITS TIMESTAMP, not
 * the final one. module_map keeps every module's [load_ts, unload_ts)
 * validity interval and answers resolve(ip, timestamp_ns) accordingly.
 *
 * Intervals are kept sorted by base_va; resolve() binary-searches the
 * address and scans only the modules whose base lies within the largest
 * module size below it.
 */

#include "services/callstack/records.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace rocprofsys::services::callstack
{

/**
 * @brief Time-aware view of the loaded-module set for one capture.
 *
 * Fed by every maps_init_record / maps_delta_record seen while decoding a
 * stream, in wire order. A profile that carries its module map alongside
 * its samples can be symbolized without reading /proc/<pid>/maps, even in
 * another process.
 */
class module_map
{
public:
    /** @brief One loaded module, as returned by resolve(). */
    struct module_ref
    {
        /** Runtime start address of the first executable mapping (page-aligned). */
        std::uint64_t base_va = 0;
        /** Span (in bytes) covered by the module's executable mappings. */
        std::uint64_t size = 0;
        /** ELF file offset at base_va. */
        std::uint64_t file_offset = 0;
        /** Absolute filesystem path of the backing ELF. */
        std::string path;

        [[nodiscard]] bool operator==(const module_ref&) const = default;
    };

    /** @brief Seed the map with the full module list observed at session start. */
    void apply(const maps_init_record& rec);

    /** @brief Apply one add/remove delta observed mid-capture. */
    void apply(const maps_delta_record& rec);

    /**
     * @brief Resolve an instruction pointer against the module loaded at @p timestamp_ns.
     *
     * A module is a candidate when `load_ts <= timestamp_ns` and, if it
     * was later removed, `timestamp_ns` is strictly before its
     * `unload_ts`. @p instruction_pointer must additionally fall inside
     * `[base_va, base_va + size)`.
     *
     * @param instruction_pointer Instruction pointer to resolve.
     * @param timestamp_ns Sample timestamp to resolve against.
     * @return The covering module, or std::nullopt if no module was loaded
     *         at that address at that time.
     */
    [[nodiscard]] std::optional<module_ref> resolve(std::uint64_t instruction_pointer,
                                                    std::uint64_t timestamp_ns) const;

    /** @brief Modules loaded at @p timestamp_ns, by the rule of resolve(). */
    [[nodiscard]] std::vector<module_ref> loaded_at(std::uint64_t timestamp_ns) const;

    /** Names a set of loaded modules; see set_id_at(). */
    using set_id = std::pair<std::uint64_t, std::size_t>;

    /**
     * @brief Equal values mean the same set of loaded modules.
     *
     * Changes between two timestamps with a load or unload between them, and when a
     * maps record is applied.
     */
    [[nodiscard]] set_id set_id_at(std::uint64_t timestamp_ns) const;

private:
    /** @brief One module's validity window, half-open: [load_ts, unload_ts). */
    struct interval
    {
        module_ref                   mod;
        std::uint64_t                load_ts = 0;
        std::optional<std::uint64_t> unload_ts;
    };

    void add_module(const module_info& mod, std::uint64_t load_ts);
    void remove_module(const module_info& mod, std::uint64_t unload_ts);

    /** Sorted by base_va; equal base_va keep insertion order. */
    std::vector<interval> m_intervals;
    std::uint64_t         m_max_size = 0;
    /** Load and unload timestamps, sorted. */
    std::vector<std::uint64_t> m_event_timestamps;
    /** Number of maps records applied. */
    std::uint64_t m_version = 0;
};

}  // namespace rocprofsys::services::callstack
