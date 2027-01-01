// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "link_map.hpp"
#include "common/path.hpp"
#include "core/config.hpp"
#include <regex>

#include "logger/debug.hpp"

#include <dlfcn.h>
#include <link.h>
#include <set>
#include <string>
#include <string_view>

namespace rocprofsys::binary
{
namespace
{
const open_modes_vec_t default_link_open_modes = { (RTLD_LAZY | RTLD_NOLOAD),
                                                   (RTLD_LAZY | RTLD_LOCAL) };
}

std::optional<std::string>
get_linked_path(const char* _name, open_modes_vec_t&& _open_modes)
{
    if(_name == nullptr)
    {
        return config::get_exe_realpath();
    }

    if(_open_modes.empty())
    {
        _open_modes = default_link_open_modes;
    }

    void* _handle = nullptr;
    bool  _noload = false;
    for(auto const _mode : _open_modes)
    {
        _handle = dlopen(_name, _mode);
        _noload = (_mode & RTLD_NOLOAD) == RTLD_NOLOAD;
        if(_handle)
        {
            break;
        }
    }

    if(_handle)
    {
        struct link_map* _link_map = nullptr;
        dlinfo(_handle, RTLD_DI_LINKMAP, &_link_map);
        if(_link_map != nullptr && !std::string_view{ _link_map->l_name }.empty())
        {
            return path::realpath(_link_map->l_name);
        }
        if(!_noload)
        {
            dlclose(_handle);
        }
    }

    return std::optional<std::string>{};
}

std::set<link_file>
get_link_map(const char* _lib, const std::string& _exclude_linked_by,
             const std::string& _exclude_re, open_modes_vec_t&& _open_modes)
{
    if(_open_modes.empty())
    {
        _open_modes = default_link_open_modes;
    }

    auto const _get_chain = [&_open_modes](const char* _name) {
        void* _handle = nullptr;
        bool  _noload = false;
        for(auto const _mode : _open_modes)
        {
            _handle = dlopen(_name, _mode);
            _noload = (_mode & RTLD_NOLOAD) == RTLD_NOLOAD;
            if(_handle)
            {
                break;
            }
        }

        auto _chain = std::set<std::string>{};
        if(_handle)
        {
            struct link_map* _link_map = nullptr;
            dlinfo(_handle, RTLD_DI_LINKMAP, &_link_map);
            struct link_map const* _next = _link_map;
            while(_next)
            {
                if(_name == nullptr && _next == _link_map &&
                   std::string_view{ _next->l_name }.empty())
                {
                    // only insert exe name if dlopened the exe and
                    // empty name is first entry
                    _chain.emplace(config::get_exe_realpath());
                }
                else if(!std::string_view{ _next->l_name }.empty())
                {
                    _chain.emplace(_next->l_name);
                }
                _next = _next->l_next;
            }

            if(!_noload)
            {
                dlclose(_handle);
            }
        }
        return _chain;
    };

    auto const _full_chain = _get_chain(_lib);
    auto       _excl_chain = _exclude_linked_by.empty()
                                 ? std::set<std::string>{}
                                 : _get_chain(_exclude_linked_by.c_str());
    auto       _fini_chain = std::set<link_file>{};

    for(const auto& itr : _full_chain)
    {
        if(!_excl_chain.contains(itr))
        {
            if(_exclude_re.empty() || !std::regex_search(itr, std::regex{ _exclude_re }))
            {
                _fini_chain.emplace(itr);
            }
            else
            {
                _excl_chain.emplace(itr);
            }
        }
    }

    auto const _name = (!_lib) ? config::get_exe_realpath() : std::string{ _lib };
    for(const auto& itr : _fini_chain)
    {
        LOG_DEBUG("[linkmap][{}]: {}", path::filename(_name), itr.real());
    }

    for(const auto& itr : _excl_chain)
    {
        LOG_DEBUG("[linkmap][{}]: {}", _exclude_linked_by, link_file{ itr }.real());
    }

    return _fini_chain;
}

bool
link_file::operator<(const link_file& _rhs) const
{
    if(name == _rhs.name)
    {
        return false;
    }

    auto const _lhs_base = base();
    auto const _lhs_real = real();
    auto const _rhs_base = _rhs.base();
    auto const _rhs_real = _rhs.real();

    if(_lhs_base == _rhs_base || _lhs_real == _rhs_real)
    {
        return false;
    }

    return (_lhs_real < _rhs_real);
}

std::string
link_file::base() const
{
    return path::filename(name);
}

std::string
link_file::real() const
{
    return path::realpath(name);
}
}  // namespace rocprofsys::binary
