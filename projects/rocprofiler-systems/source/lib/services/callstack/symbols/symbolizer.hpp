// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file symbolizer.hpp
 * @brief Names the instruction pointers of recorded call stacks.
 */

#include "services/callstack/module_map.hpp"
#include "services/callstack/symbols/symbol_table.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>

namespace rocprofsys::services::callstack::symbols
{

/**
 * @brief Names instruction pointers from the files of the modules that contain them.
 *
 * Reads only the files, so it also works after the recorded process has exited. Keeps one
 * symbol_table per file, read on first use. Not thread-safe.
 */
class symbolizer
{
public:
    /**
     * @brief Name the function at @p runtime_address.
     *
     * @param module          The module that was loaded there when the sample was taken
     *                        (see module_map::resolve).
     * @param runtime_address The sampled address.
     * @return "function(args)"; "<file name>+0x<address in the file>" if no function
     *         contains the address; empty if the module's file cannot be opened.
     */
    [[nodiscard]] std::string resolve(const module_map::module_ref& module,
                                      std::uint64_t                 runtime_address);

private:
    std::unordered_map<std::string, symbol_table> m_tables;  // by path
};

}  // namespace rocprofsys::services::callstack::symbols
