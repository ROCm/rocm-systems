// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file dl_module_watcher.hpp
 * @brief Tells which modules the process has loaded, and what changes.
 *
 * Walks dl_iterate_phdr for the shared objects, the main executable and the vDSO.
 * snapshot() returns the whole list, poll() the modules added and removed since the
 * last walk. With these records post-processing resolves an address against the module
 * that was mapped at the sample's time, also after a dlopen or dlclose.
 */

#include "services/callstack/records.hpp"

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace rocprofsys::services::callstack
{

/**
 * @brief Reports the loaded modules, see the file comment.
 *
 * Call snapshot() once at session start, then poll() periodically.
 *
 * @note Not thread-safe.
 */
class dl_module_watcher
{
public:
    dl_module_watcher() noexcept;
    ~dl_module_watcher();

    dl_module_watcher(const dl_module_watcher&)            = delete;
    dl_module_watcher& operator=(const dl_module_watcher&) = delete;
    dl_module_watcher(dl_module_watcher&&)                 = delete;
    dl_module_watcher& operator=(dl_module_watcher&&)      = delete;

    /**
     * @brief Walk the loaded modules now.
     * @return All of them; timestamp_ns is the observation time.
     */
    [[nodiscard]] maps_init_record snapshot();

    /**
     * @brief Re-walk loaded modules and diff against the previous known-set.
     *
     * Modules with the same path but a different base_va are reported
     * as a remove of the old entry followed by an add of the new one.
     * A changed size or file_offset alone gives no delta.
     *
     * When the dynamic linker's load/unload counters (dlpi_adds/dlpi_subs)
     * are unchanged since the last walk, poll() returns without walking.
     *
     * An add is stamped with the previous observation time so that samples
     * taken between the dlopen and this poll still resolve to the new
     * module; a remove is stamped with the observation time. If the same
     * base_va is both removed and re-added in one poll, the add is stamped
     * with the observation time to keep the two intervals disjoint.
     *
     * @note Limits: a dlopen followed by a dlclose between two polls is
     *       never reported, and a library unloaded then reloaded at the
     *       same address and path between polls yields no delta.
     *
     * @return Removes first, then adds, both in iteration order.
     */
    [[nodiscard]] std::vector<maps_delta_record> poll();

    /** @brief Time of the last snapshot() or poll(). A library whose load ended before it
     * is in the records returned so far. */
    [[nodiscard]] std::uint64_t last_observed_ns() const noexcept
    {
        return m_last_observed_ns;
    }

private:
    [[nodiscard]] std::vector<module_info> collect_current_modules() const;
    [[nodiscard]] static std::uint64_t     now_ns() noexcept;

    /** (dlpi_adds, dlpi_subs) at the last walk; changes iff a library was loaded or
     * unloaded. */
    using generation_stamp = std::pair<unsigned long long, unsigned long long>;

    std::vector<module_info>        m_known;
    std::optional<generation_stamp> m_generation;
    std::uint64_t                   m_last_observed_ns = 0;
};

}  // namespace rocprofsys::services::callstack
