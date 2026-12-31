// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/call_tree_report.hpp"

#include <cstdint>
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>

namespace rocprofsys
{
/**
 * @brief Call-tree report of the CPU time in sampled call stacks: the
 * sampling_cpu_clock text and JSON files.
 *
 * Every frame of a stack gets the CPU time of the stack. A stack is added to the tree at
 * once and is not kept, because a run has very many of them.
 *
 * In the tree layout each level of a recursion is its own row. In the flat layout a
 * function counts once per sample, also when it is in the stack many times: otherwise a
 * recursive function would get more CPU time than its thread used. COUNT is then the
 * number of samples with the function, and % SELF the share of its time in which it was
 * the innermost frame.
 */
class sampling_cpu_clock_report
{
public:
    explicit sampling_cpu_clock_report(report_settings settings);

    // A copy would index the rows of the original
    sampling_cpu_clock_report(const sampling_cpu_clock_report&)            = delete;
    sampling_cpu_clock_report& operator=(const sampling_cpu_clock_report&) = delete;
    sampling_cpu_clock_report(sampling_cpu_clock_report&&)                 = default;
    sampling_cpu_clock_report& operator=(sampling_cpu_clock_report&&)      = default;
    ~sampling_cpu_clock_report()                                           = default;

    /**
     * @brief Adds one sampled call stack.
     *
     * @param thread_id Thread that was sampled.
     * @param frames    Function names, from the outermost to the innermost.
     * @param cpu_time  CPU time that the stack stands for.
     */
    void add_stack(std::uint64_t thread_id, std::span<const std::string> frames,
                   report_nanoseconds cpu_time);

    /// True when no stack with a frame was added.
    [[nodiscard]] bool empty() const noexcept;

    /// The table of the text file.
    [[nodiscard("the table is the report")]] std::string text() const;

    /// The document of the JSON file.
    [[nodiscard("the document is the report")]] std::string json() const;

private:
    // Rows of a flat tree by function name; a key views the name in its row
    using function_rows = std::unordered_map<std::string_view, call_tree::call_node*>;

    void add_path(call_tree::call_node& root, std::span<const std::string> frames,
                  report_nanoseconds cpu_time) const;
    void add_functions(call_tree::call_node& root, function_rows& rows,
                       std::span<const std::string> frames,
                       report_nanoseconds           cpu_time) const;
    // The flat row for a function; a timeline gets a new one for every call
    [[nodiscard]] call_tree::call_node& function_row(call_tree::call_node& root,
                                                     function_rows&        rows,
                                                     const std::string&    name) const;

    report_settings         m_settings;
    call_tree::thread_trees m_trees;
    std::set<std::uint64_t> m_threads;
    // One index per tree of m_trees; empty in the tree layout and with a timeline
    std::map<std::uint64_t, function_rows> m_function_rows;
};

}  // namespace rocprofsys
