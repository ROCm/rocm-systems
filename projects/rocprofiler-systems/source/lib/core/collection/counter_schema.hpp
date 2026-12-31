// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/agent.hpp"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace rocprofsys::collection
{
using schema_id = std::uint32_t;

/** Value of a column that has no value in a sample. */
inline constexpr double k_no_value = std::numeric_limits<double>::quiet_NaN();

/** pmc_info description of a hardware counter; stays default for the other sources. */
struct counter_info
{
    std::string block;
    std::string expression;
    bool        is_constant = false;
    bool        is_derived  = false;

    bool operator==(const counter_info&) const = default;
};

/** One output column: one metric of one device. The source builds the names, because only
 * it knows what the column is; each processor reads only its own (see the fields). The
 * names are the published output contract: a change shows in the files users read. */
struct column_spec
{
    /** rocpd pmc_info symbol. */
    std::string symbol;
    /** rocpd pmc_info description. */
    std::string description;
    /** Unit of the Perfetto counter track and of the rocpd pmc_info. */
    std::string unit;
    /** rocpd pmc_info name, unique per agent. rocpd only. */
    std::string pmc_name;
    /** Name of the Perfetto counter track. Perfetto only. */
    std::string perfetto_track_name;
    /** Name of the rocpd track. rocpd only. */
    std::string rocpd_track_name;
    /** ROCPROFSYS_CATEGORY_* id; the Perfetto category of the track. */
    std::uint32_t category_id = 0;
    counter_info  counter{};

    bool operator==(const column_spec&) const = default;
};

/** The columns one device writes per sample. Stored once in the metadata registry. */
struct counter_schema
{
    agent_type agent = agent_type::cpu;
    /** Agent type index used for the rocpd agent lookup. rocpd only. */
    std::uint32_t agent_index = 0;
    /** pmc_info target_arch ("GPU", "CPU", "NIC"). rocpd only. */
    std::string target_arch;
    /** rocpd event category of the samples. rocpd only. */
    std::string              event_category;
    std::vector<column_spec> columns;
    /** OS id of the thread the columns count, for per-thread schemas. rocpd only. */
    std::optional<std::uint64_t> thread_id = std::nullopt;

    bool operator==(const counter_schema&) const = default;
};
}  // namespace rocprofsys::collection
