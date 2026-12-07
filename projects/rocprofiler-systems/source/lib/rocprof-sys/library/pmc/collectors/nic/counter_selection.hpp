// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common/delimit.hpp"
#include "common/string_utility.hpp"

#include <algorithm>
#include <array>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fnmatch.h>

namespace rocprofsys::pmc::collectors::nic
{

/// Counters sampled when ROCPROFSYS_AINIC_METRICS is empty. Drivers name the same
/// counter differently (ionic tx_rdma_ucast_bytes, bnxt_re tx_bytes), so each metric
/// has one glob per naming scheme.
inline constexpr auto k_default_counter_globs = std::to_array<std::string_view>({
    // RDMA bytes
    "[tr]x_bytes",
    "[tr]x_rdma_ucast_bytes",
    // RDMA packets
    "[tr]x_pkts",
    "[tr]x_rdma_ucast_pkts",
    // congestion notifications
    "[tr]x_rdma_cnp_pkts",
    "np_cnp_pkts",
    "rp_cnp_handled",
    // sequence errors
    "*seq_err*",
    "out_of_sequence",
    // ACK timeouts
    "*ack_timeout*",
});

/**
 * @brief The RDMA counters that ROCPROFSYS_AINIC_METRICS selects.
 *
 * A default-constructed selection selects no counter.
 */
class counter_selection
{
public:
    /**
     * @brief Parse ROCPROFSYS_AINIC_METRICS.
     *
     * Empty selects k_default_counter_globs, "all" or "on" every counter, and "none" or
     * "off" none. Otherwise the entries are separated by commas or semicolons, and each
     * is a shell-style glob (*, ?, [...]) matched against the whole counter name, with
     * both lower-cased: TX_BYTES selects tx_bytes, and bytes selects nothing.
     */
    [[nodiscard]] static counter_selection parse(std::string_view setting)
    {
        const auto special = utility::string::to_lower(utility::string::trim(setting));
        if(special == "all" || special == "on")
        {
            return counter_selection{ std::vector<entry>{
                entry{ .glob = "*", .as_written = {} } } };
        }
        if(special == "none" || special == "off")
        {
            return {};
        }

        const auto tokens = delimit(std::string{ setting }, ",;");
        auto       listed =
            tokens | std::views::transform([](const std::string& token) {
                return std::string{ utility::string::trim(token) };
            }) |
            std::views::filter([](const std::string& item) { return !item.empty(); }) |
            std::views::transform([](std::string item) {
                return entry{ .glob       = utility::string::to_lower(item),
                              .as_written = std::move(item) };
            });
        std::vector<entry> entries(listed.begin(), listed.end());
        if(entries.empty())
        {
            auto defaults =
                k_default_counter_globs |
                std::views::transform([](std::string_view glob) {
                    return entry{ .glob = std::string{ glob }, .as_written = {} };
                });
            entries.assign(defaults.begin(), defaults.end());
        }
        return counter_selection{ std::move(entries) };
    }

    counter_selection() = default;

    /// Whether the counter named @p counter_name is sampled.
    [[nodiscard]] bool selects(std::string_view counter_name) const
    {
        return std::ranges::any_of(m_entries, [counter_name](const entry& item) {
            return glob_matches(item.glob, counter_name);
        });
    }

    /// True for "none": no counter is sampled, as the user asked.
    [[nodiscard]] bool selects_nothing() const noexcept { return m_entries.empty(); }

    /**
     * @brief The entries the user listed that select none of @p counter_names, as the
     * user wrote them.
     *
     * Always empty for the defaults, "all" and "none": a default glob for another
     * driver's names matching nothing is normal.
     */
    template <std::ranges::input_range Names>
    [[nodiscard]] std::vector<std::string> unmatched_entries(
        const Names& counter_names) const
    {
        auto unmatched =
            m_entries | std::views::filter([&counter_names](const entry& item) {
                return !item.as_written.empty() &&
                       std::ranges::none_of(counter_names, [&item](const auto& name) {
                           return glob_matches(item.glob, name);
                       });
            }) |
            std::views::transform(&entry::as_written);
        return { unmatched.begin(), unmatched.end() };
    }

private:
    struct entry
    {
        std::string glob;        ///< lower-cased
        std::string as_written;  ///< the user's entry; empty for the defaults and "all"
    };

    explicit counter_selection(std::vector<entry> entries)
    : m_entries{ std::move(entries) }
    {}

    [[nodiscard]] static bool glob_matches(const std::string& glob,
                                           std::string_view   counter_name)
    {
        const auto name = utility::string::to_lower(counter_name);
        return fnmatch(glob.c_str(), name.c_str(), 0) == 0;
    }

    std::vector<entry> m_entries;
};

}  // namespace rocprofsys::pmc::collectors::nic
