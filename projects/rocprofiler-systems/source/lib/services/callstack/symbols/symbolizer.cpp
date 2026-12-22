// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/callstack/symbols/symbolizer.hpp"
#include "common/path.hpp"
#include "services/callstack/module_map.hpp"

#include <fmt/format.h>

#include <cstdint>
#include <string>
#include <string_view>

namespace rocprofsys::services::callstack::symbols
{

namespace
{

/** The vDSO has no file. dl_iterate_phdr gives it this name or none (see
 *  dl_module_watcher). */
[[nodiscard]] bool
is_vdso(std::string_view file_name)
{
    return file_name == "linux-vdso.so.1" || file_name == "[vdso]";
}

}  // namespace

std::string
symbolizer::resolve(const module_map::module_ref& module, std::uint64_t runtime_address)
{
    const auto file_name = path::filename(module.path);
    const auto offset    = runtime_address - module.base_va;
    if(is_vdso(file_name))
    {
        return fmt::format("{}+0x{:x}", file_name, offset);
    }

    const auto& table = m_tables.try_emplace(module.path, module.path).first->second;
    if(!table.is_open())
    {
        return {};
    }
    const auto address = table.address_of(offset + module.file_offset);
    return table.find(address).value_or(fmt::format("{}+0x{:x}", file_name, address));
}

}  // namespace rocprofsys::services::callstack::symbols
