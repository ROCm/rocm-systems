// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file symbol_name.hpp
 * @brief Display names of symbols: suffix removal, demangling and noise removal.
 */

#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>

#include <cxxabi.h>

namespace rocprofsys::services::callstack::symbols
{

/** @brief Makes the name shown to users from the raw name of a symbol. */
class symbol_name
{
public:
    /** The name a user knows, from the @p raw one in the symbol table: "a::b(int)" from
     *  "_ZN1a1bEi.cold", "memcpy" from "memcpy@@GLIBC_2.14". */
    [[nodiscard]] static std::string for_display(std::string_view raw)
    {
        // A symbol version, and the parts and copies GCC makes of a function.
        for(const std::string_view suffix :
            { "@", ".cold", ".part.", ".constprop.", ".isra.", ".lto_priv." })
        {
            raw = raw.substr(0, raw.find(suffix));
        }
        std::string name = demangle(raw);
        clean(name);
        return name;
    }

private:
    /** Keeps the parameter list intact (callers want signatures); only
     *  strips clone tags and "(anonymous namespace)::" noise. */
    static void clean(std::string& name)
    {
        if(const auto pos = name.find(" [clone "); pos != std::string::npos)
        {
            name.erase(pos);
        }

        const std::string anon = "(anonymous namespace)::";
        for(std::size_t pos = name.find(anon); pos != std::string::npos;
            pos             = name.find(anon, pos))
        {
            name.erase(pos, anon.size());
        }
    }

    /** Itanium demangle via abi::__cxa_demangle; returns @p mangled
     *  unchanged if demangling fails. */
    [[nodiscard]] static std::string demangle(std::string_view mangled)
    {
        struct free_deleter
        {
            // Frees the malloc'd buffer __cxa_demangle allocates; no
            // alternative to std::free for that buffer.
            // NOLINTNEXTLINE(cppcoreguidelines-no-malloc)
            void operator()(char* ptr) const noexcept { std::free(ptr); }
        };

        int                                       status = 0;
        const std::unique_ptr<char, free_deleter> demangled{ abi::__cxa_demangle(
            std::string{ mangled }.c_str(), nullptr, nullptr, &status) };
        if(status == 0 && demangled != nullptr)
        {
            return demangled.get();
        }
        return std::string{ mangled };
    }
};

}  // namespace rocprofsys::services::callstack::symbols
