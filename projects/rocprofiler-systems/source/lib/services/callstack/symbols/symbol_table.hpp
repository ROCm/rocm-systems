// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file symbol_table.hpp
 * @brief Finds the function at an address of one ELF file.
 */

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <elfutils/libdwfl.h>

namespace rocprofsys::services::callstack::symbols
{

/**
 * @brief The function symbols of one ELF file, sorted by address.
 *
 * libdwfl reads them once, in the constructor: from .symtab, of the file itself or of its
 * separate debug file, else from .dynsym and .gnu_debugdata. A symbol without a size
 * names nothing, because where it ends is not known.
 */
class symbol_table
{
public:
    /** @brief Reads the function symbols of the file at @p path. */
    explicit symbol_table(const std::string& path);

    /** @brief False if the file could not be opened as ELF. The table is then empty. */
    [[nodiscard]] bool is_open() const noexcept { return m_module != nullptr; }

    /**
     * @brief Translate an offset in the file into the ELF address that find() takes.
     * @return The address; @p file_offset itself if no loaded segment contains it.
     */
    [[nodiscard]] std::uint64_t address_of(std::uint64_t file_offset) const;

    /**
     * @brief Name the function that contains @p address.
     *
     * Of nested functions the innermost one gives the name. Of symbols with the same
     * start: the smallest, then a global one, then one that new programs can still link
     * to (free, not cfree), then the one with the fewest leading underscores, then the
     * shortest, then the first in alphabetical order.
     *
     * @return The name for display (see name_for_display), or std::nullopt if no function
     *         contains @p address.
     */
    [[nodiscard]] std::optional<std::string> find(std::uint64_t address) const;

private:
    struct function
    {
        std::uint64_t start = 0;
        std::uint64_t end   = 0;
        // The greatest end of this function and all before it: find() stops here when no
        // earlier function can contain the address.
        std::uint64_t reach     = 0;
        const char*   name      = nullptr;  // owned by m_dwfl
        bool          is_global = false;
        bool          is_old    = false;  // see find_old_names()
    };

    struct dwfl_deleter
    {
        void operator()(Dwfl* dwfl) const noexcept { dwfl_end(dwfl); }
    };

    [[nodiscard]] static bool sorts_before(const function& lhs, const function& rhs);

    std::unique_ptr<Dwfl, dwfl_deleter> m_dwfl;
    Dwfl_Module*                        m_module = nullptr;  // owned by m_dwfl
    std::vector<function>               m_functions;
};

}  // namespace rocprofsys::services::callstack::symbols
