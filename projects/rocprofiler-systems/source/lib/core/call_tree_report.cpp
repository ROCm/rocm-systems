// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/call_tree_report.hpp"
#include "common/string_utility.hpp"

#include <fmt/base.h>
#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <ranges>
#include <ratio>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocprofsys
{
namespace
{
using call_tree::call_node;
using call_tree::thread_trees;

constexpr std::size_t      k_indent_per_depth    = 2;
constexpr std::string_view k_collapsed_prefix    = ">>> ";
constexpr std::string_view k_branch_marker       = "|_";
constexpr std::size_t      k_narrow_column_width = 6;
constexpr std::size_t      k_value_column_width  = 8;
constexpr std::size_t      k_frame_overhead      = 3;
// Wider labels are cut with an ellipsis, narrower ones without, as timemory does
constexpr std::int32_t     k_min_width_with_ellipsis = 20;
constexpr std::string_view k_ellipsis                = "...";

constexpr std::array<std::string_view, 6> k_value_column_names{ "SUM", "MEAN", "MIN",
                                                                "MAX", "VAR",  "STDDEV" };
constexpr std::size_t                     k_value_columns = k_value_column_names.size();

[[nodiscard]] double
scale_to_unit(const report_settings& settings)
{
    return std::chrono::duration<double>{ std::chrono::seconds{ 1 } } /
           settings.unit.length;
}

struct report_row
{
    std::string      label;
    const call_node* entry;
    std::size_t      depth;
};

struct row_builder
{
    std::vector<report_row> rows;
    std::string_view        prefix;
    std::size_t             max_depth;

    void add_children(const call_node& parent, std::size_t depth)
    {
        if(depth >= max_depth)
        {
            return;
        }
        for(const auto& kid : parent.children)
        {
            auto const label = depth == 0 ? fmt::format("{}{}", prefix, kid.name)
                                          : fmt::format("{}{:{}}{}{}", prefix, "",
                                                        k_indent_per_depth * (depth - 1),
                                                        k_branch_marker, kid.name);
            rows.push_back({ .label = label, .entry = &kid, .depth = depth });
            add_children(kid, depth + 1);
        }
    }
};

[[nodiscard]] std::vector<report_row>
build_rows(const thread_trees& trees, const report_settings& settings)
{
    row_builder rows{ .rows = {}, .prefix = {}, .max_depth = settings.max_depth };
    std::size_t thread_ordinal = 0;
    for(const auto& [thread_id, root] : trees.by_thread)
    {
        auto const prefix = settings.collapse_threads
                                ? std::string{ k_collapsed_prefix }
                                : fmt::format("|{}>>> ", thread_ordinal);
        rows.prefix       = prefix;
        rows.add_children(root, 0);
        ++thread_ordinal;
    }
    return std::move(rows.rows);
}

void
truncate_labels(std::vector<report_row>& rows, std::int32_t max_width_setting)
{
    auto const max_width = static_cast<std::size_t>(std::max(max_width_setting, 0));
    auto const ellipsis =
        max_width_setting > k_min_width_with_ellipsis ? k_ellipsis : std::string_view{};
    for(auto& row : rows)
    {
        if(max_width > 0 && row.label.size() > max_width)
        {
            row.label = fmt::format(
                "{}{}", row.label.substr(0, max_width - ellipsis.size()), ellipsis);
        }
    }
}

struct value_cells
{
    std::vector<std::array<double, k_value_columns>> values;
    std::array<std::size_t, k_value_columns>         widths = {};
};

[[nodiscard]] value_cells
compute_value_cells(const std::vector<report_row>& rows, const report_settings& settings)
{
    auto const  scale = scale_to_unit(settings);
    value_cells cells;
    for(const auto& row : rows)
    {
        const auto&                               stats = row.entry->data;
        std::array<double, k_value_columns> const values{
            stats.sum * scale,
            stats.mean * scale,
            stats.min * scale,
            stats.max * scale,
            stats.variance() * scale * scale,
            std::sqrt(stats.variance()) * scale
        };
        for(std::size_t column = 0; column < k_value_columns; ++column)
        {
            cells.widths[column] = std::max(
                { cells.widths[column], k_value_column_width,
                  fmt::formatted_size("{:.{}f}", values[column], settings.precision) });
        }
        cells.values.push_back(values);
    }
    return cells;
}

[[nodiscard]] std::string
format_header(std::size_t                                     label_width,
              const std::array<std::size_t, k_value_columns>& widths,
              std::string_view                                metric)
{
    auto header = fmt::format("| {:^{}} | {:^{}} | {:^{}} | {:^{}} | {:^{}} | ", "LABEL",
                              label_width, "COUNT", k_narrow_column_width, "DEPTH",
                              k_narrow_column_width, "METRIC", metric.size(), "UNITS",
                              k_narrow_column_width);
    for(std::size_t column = 0; column < k_value_columns; ++column)
    {
        // timemory left-aligns the last value heading
        auto const last = column + 1 == k_value_columns;
        fmt::format_to(std::back_inserter(header),
                       fmt::runtime(last ? "{:<{}} | " : "{:^{}} | "),
                       k_value_column_names[column], widths[column]);
    }
    fmt::format_to(std::back_inserter(header), "{:^{}} |\n", "% SELF",
                   k_narrow_column_width);
    return header;
}

[[nodiscard]] nlohmann::json
row_to_json(const report_row& row, double scale)
{
    auto const& stats = row.entry->data;
    return { { "prefix", row.label },
             { "depth", row.depth },
             { "entry",
               { { "laps", stats.count },
                 { "value", stats.total_ns },
                 { "accum", stats.total_ns },
                 { "repr_data", stats.sum * scale },
                 { "repr_display", stats.sum * scale } } },
             { "stats",
               { { "sum", stats.sum * scale },
                 { "count", stats.count },
                 { "min", stats.min * scale },
                 { "max", stats.max * scale },
                 { "sqr", stats.sum_of_squares() * scale * scale },
                 { "mean", stats.mean * scale },
                 { "stddev", std::sqrt(stats.variance()) * scale } } } };
}
}  // namespace

std::optional<timing_unit>
find_timing_unit(std::string_view name)
{
    using namespace std::chrono_literals;
    if(name.empty())
    {
        return k_timing_seconds;
    }
    struct unit_spellings
    {
        timing_unit                     unit;
        std::array<std::string_view, 4> spellings;
    };
    constexpr std::array k_units{
        unit_spellings{ .unit      = { .name = "nsec", .length = 1ns },
                        .spellings = { "nsec", "ns", "nanosecond", "nanoseconds" } },
        unit_spellings{ .unit      = { .name = "usec", .length = 1us },
                        .spellings = { "usec", "us", "microsecond", "microseconds" } },
        unit_spellings{ .unit      = { .name = "msec", .length = 1ms },
                        .spellings = { "msec", "ms", "millisecond", "milliseconds" } },
        unit_spellings{
            .unit      = { .name   = "csec",
                           .length = std::chrono::duration<std::int64_t, std::centi>{ 1 } },
            .spellings = { "csec", "cs", "centisecond", "centiseconds" } },
        unit_spellings{
            .unit      = { .name   = "dsec",
                           .length = std::chrono::duration<std::int64_t, std::deci>{ 1 } },
            .spellings = { "dsec", "ds", "decisecond", "deciseconds" } },
        unit_spellings{ .unit      = k_timing_seconds,
                        .spellings = { "sec", "s", "second", "seconds" } },
        unit_spellings{ .unit      = { .name = "min", .length = 1min },
                        .spellings = { "min", "minute", "minutes" } },
        unit_spellings{ .unit      = { .name = "hr", .length = 1h },
                        .spellings = { "hr", "hour", "hours" } },
    };
    auto const is_spelling_of = [name](const unit_spellings& entry) {
        return std::ranges::any_of(entry.spellings, [name](std::string_view spelling) {
            return utility::string::equals_ignore_case(spelling, name);
        });
    };
    auto const found = std::ranges::find_if(k_units, is_spelling_of);
    return found == k_units.end() ? std::nullopt : std::optional{ found->unit };
}

namespace call_tree
{
std::string
format_text(const thread_trees& trees, const report_settings& settings,
            const report_metric& metric)
{
    auto rows = build_rows(trees, settings);
    if(rows.empty())
    {
        return {};
    }

    truncate_labels(rows, settings.max_width);
    auto const cells = compute_value_cells(rows, settings);
    auto const label_width =
        std::ranges::max(rows | std::views::transform([](const report_row& row) {
                             return row.label.size();
                         }));
    auto const header           = format_header(label_width, cells.widths, metric.name);
    auto       column_separator = header;
    std::ranges::replace_if(
        column_separator, [](char chr) { return chr != '|' && chr != '\n'; }, '-');
    auto const frame_width = header.size() - k_frame_overhead;
    auto const banner      = fmt::format("|{:-<{}}|\n", "", frame_width);
    auto const title       = fmt::format("|{:^{}}|\n", metric.title, frame_width);

    auto table =
        fmt::format("{}{}{}{}{}", banner, title, banner, header, column_separator);
    for(std::size_t index = 0; index < rows.size(); ++index)
    {
        const auto& [label, entry, depth] = rows[index];
        fmt::format_to(std::back_inserter(table),
                       "| {:<{}} | {:>{}} | {:>{}} | {:<{}} | {:<{}} | ", label,
                       label_width, entry->data.count, k_narrow_column_width, depth,
                       k_narrow_column_width, metric.name, metric.name.size(),
                       settings.unit.name, k_narrow_column_width);
        for(std::size_t column = 0; column < k_value_columns; ++column)
        {
            fmt::format_to(std::back_inserter(table), "{:>{}.{}f} | ",
                           cells.values[index][column], cells.widths[column],
                           settings.precision);
        }
        // A node at the last shown level counts its cut-off children as its own time
        auto const has_own_figure = entry->self_time || depth + 1 < settings.max_depth;
        auto const self           = has_own_figure ? entry->self_percent() : k_percent;
        fmt::format_to(std::back_inserter(table), "{:>{}.1f} |\n", self,
                       k_narrow_column_width);
    }
    table += banner;
    return table;
}

std::string
format_json(const thread_trees& trees, const report_settings& settings,
            const report_metric& metric)
{
    constexpr std::size_t k_single_process = 1;
    auto const            rows             = build_rows(trees, settings);
    auto const            scale            = scale_to_unit(settings);
    auto                  graph            = nlohmann::json::array();
    for(const auto& row : rows)
    {
        graph.push_back(row_to_json(row, scale));
    }

    return nlohmann::json{
        { "rocprofiler-systems",
          { { std::string{ metric.name },
              { { "type", metric.name },
                { "description", metric.description },
                { "unit_value", settings.unit.length.count() },
                { "unit_repr", settings.unit.name },
                { "thread_scope_only", false },
                { "thread_count", trees.thread_count },
                { "mpi_size", settings.mpi_size },
                { "upcxx_size", k_single_process },
                { "process_count", k_single_process },
                { "num_ranks", k_single_process },
                { "concurrency", trees.thread_count },
                { "ranks",
                  { { { "rank", settings.rank },
                      { "graph_size", rows.size() },
                      { "graph", graph } } } } } } } }
    }.dump(4, ' ', false, nlohmann::json::error_handler_t::replace);
}
}  // namespace call_tree
}  // namespace rocprofsys
