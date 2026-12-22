// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/callstack/symbols/symbol_table.hpp"
#include "services/callstack/symbols/symbol_name.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

#include <elf.h>
#include <elfutils/libdwfl.h>
#include <gelf.h>
#include <libelf.h>

namespace rocprofsys::services::callstack::symbols
{

namespace
{

[[nodiscard]] bool
is_sized_function(const GElf_Sym& sym)
{
    // Assembly functions often have no type.
    const auto type = GELF_ST_TYPE(sym.st_info);
    return sym.st_size != 0 && sym.st_shndx != SHN_UNDEF &&
           (type == STT_FUNC || type == STT_GNU_IFUNC || type == STT_NOTYPE);
}

[[nodiscard]] std::string_view
without_version(std::string_view name)
{
    return name.substr(0, name.find('@'));
}

using name_at_address = std::pair<std::uint64_t, std::string_view>;

// The names that a library keeps only for programs linked with an older version of it,
// such as cfree for free. Read from .gnu.version, because libdwfl shows this mark (one
// "@" in the name) only for names from .symtab, which most installed libraries lack.
[[nodiscard]] std::set<name_at_address>
find_old_names(Elf* elf)
{
    Elf_Data* symbols  = nullptr;
    Elf_Data* versions = nullptr;
    GElf_Word strings  = 0;
    for(Elf_Scn* section = elf_nextscn(elf, nullptr); section != nullptr;
        section          = elf_nextscn(elf, section))
    {
        GElf_Shdr header{};
        gelf_getshdr(section, &header);
        if(header.sh_type == SHT_DYNSYM)
        {
            symbols = elf_getdata(section, nullptr);
            strings = header.sh_link;
        }
        else if(header.sh_type == SHT_GNU_versym)
        {
            versions = elf_getdata(section, nullptr);
        }
    }

    constexpr GElf_Versym     k_hidden = 0x8000;  // not in elf.h
    std::set<name_at_address> old_names;
    std::set<name_at_address> current_names;
    GElf_Sym                  sym{};
    GElf_Versym               version = 0;
    for(int i = 1; gelf_getsym(symbols, i, &sym) != nullptr &&
                   gelf_getversym(versions, i, &version) != nullptr;
        ++i)
    {
        if(const char* const name = elf_strptr(elf, strings, sym.st_name))
        {
            auto& names = (version & k_hidden) != 0 ? old_names : current_names;
            names.emplace(sym.st_value, name);
        }
    }
    // One name can have an old and a current version of the same function.
    std::erase_if(old_names, [&current_names](const name_at_address& old_name) {
        return current_names.contains(old_name);
    });
    return old_names;
}

}  // namespace

symbol_table::symbol_table(const std::string& path)
{
    // libdwfl reads the char* that debuginfo_path points to; nullptr selects its default
    // search path (".debug" next to the file, /usr/lib/debug).
    static char*                s_debuginfo_path = nullptr;
    static const Dwfl_Callbacks k_callbacks{
        .find_elf        = dwfl_build_id_find_elf,
        .find_debuginfo  = dwfl_standard_find_debuginfo,
        .section_address = dwfl_offline_section_address,
        .debuginfo_path  = &s_debuginfo_path,
    };
    m_dwfl.reset(dwfl_begin(&k_callbacks));
    if(m_dwfl == nullptr)
    {
        return;
    }
    dwfl_report_begin(m_dwfl.get());
    // Base 0 plus p_vaddr: libdwfl's addresses are then the file's own.
    m_module = dwfl_report_elf(m_dwfl.get(), path.c_str(), path.c_str(), -1, 0, true);
    dwfl_report_end(m_dwfl.get(), nullptr, nullptr);

    GElf_Addr  bias      = 0;
    const auto old_names = find_old_names(dwfl_module_getelf(m_module, &bias));
    const int  count     = dwfl_module_getsymtab(m_module);
    for(int i = 1; i < count; ++i)  // symbol 0 is always the null symbol
    {
        GElf_Sym          sym{};
        const char* const name = dwfl_module_getsym(m_module, i, &sym, nullptr);
        if(name != nullptr && *name != '\0' && is_sized_function(sym))
        {
            m_functions.push_back({ .start     = sym.st_value,
                                    .end       = sym.st_value + sym.st_size,
                                    .name      = name,
                                    .is_global = GELF_ST_BIND(sym.st_info) != STB_LOCAL,
                                    .is_old    = old_names.contains(
                                        { sym.st_value, without_version(name) }) });
        }
    }
    std::ranges::sort(m_functions, sorts_before);

    std::uint64_t reach = 0;
    for(auto& func : m_functions)
    {
        reach      = std::max(reach, func.end);
        func.reach = reach;
    }
}

// find() takes the last function that contains the address, so the preferred one sorts
// last.
bool
symbol_table::sorts_before(const function& lhs, const function& rhs)
{
    if(lhs.start != rhs.start)
    {
        return lhs.start < rhs.start;
    }
    const auto lhs_name        = without_version(lhs.name);
    const auto rhs_name        = without_version(rhs.name);
    const auto lhs_underscores = lhs_name.find_first_not_of('_');
    const auto rhs_underscores = rhs_name.find_first_not_of('_');
    const auto lhs_length      = lhs_name.size();
    const auto rhs_length      = rhs_name.size();
    return std::tie(rhs.end, lhs.is_global, rhs.is_old, rhs_underscores, rhs_length,
                    rhs_name) < std::tie(lhs.end, rhs.is_global, lhs.is_old,
                                         lhs_underscores, lhs_length, lhs_name);
}

std::uint64_t
symbol_table::address_of(std::uint64_t file_offset) const
{
    GElf_Addr   bias  = 0;
    Elf* const  elf   = dwfl_module_getelf(m_module, &bias);
    std::size_t count = 0;
    elf_getphdrnum(elf, &count);
    for(std::size_t i = 0; i < count; ++i)
    {
        GElf_Phdr segment{};
        if(gelf_getphdr(elf, static_cast<int>(i), &segment) != nullptr &&
           segment.p_type == PT_LOAD && file_offset >= segment.p_offset &&
           file_offset - segment.p_offset < segment.p_filesz)
        {
            return file_offset - segment.p_offset + segment.p_vaddr;
        }
    }
    return file_offset;
}

std::optional<std::string>
symbol_table::find(std::uint64_t address) const
{
    auto candidate = std::ranges::upper_bound(m_functions, address, {}, &function::start);
    while(candidate != m_functions.begin())
    {
        --candidate;
        if(address >= candidate->reach)
        {
            break;
        }
        if(address < candidate->end)
        {
            return symbol_name::for_display(candidate->name);
        }
    }
    return std::nullopt;
}

}  // namespace rocprofsys::services::callstack::symbols
