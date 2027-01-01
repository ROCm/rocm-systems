// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "config.hpp"

#include <timemory/settings.hpp>

#include <optional>
#include <string>
#include <utility>

namespace rocprofsys::inline config
{
template <typename Tp>
bool
set_setting_value(const std::string& _name, Tp&& _v,
                  settings::update_type _upd = settings::update_type::user)
{
    auto* _instance = tim::settings::instance();
    if(!_instance)
    {
        return false;
    }

    auto const _setting = _instance->find(_name);
    if(_setting == _instance->end())
    {
        return false;
    }
    if(!_setting->second)
    {
        return false;
    }

    auto const& itr      = _setting->second;
    auto const  _old_upd = itr->get_updated_type();

    auto const _success = itr->set(std::forward<Tp>(_v), _upd);
    if(!_success)
    {
        itr->set_updated(_old_upd);
    }

    return _success;
}

template <typename Tp>
bool
set_default_setting_value(const std::string& _name, Tp&& _v)
{
    auto* _instance = tim::settings::instance();
    if(!_instance)
    {
        return false;
    }

    auto const _setting = _instance->find(_name);
    if(_setting == _instance->end())
    {
        return false;
    }
    if(!_setting->second)
    {
        return false;
    }

    if(_setting->second->get_config_updated() || _setting->second->get_environ_updated())
    {
        return false;
    }
    return _setting->second->set(std::forward<Tp>(_v));
}

template <typename Tp>
std::optional<Tp>
get_setting_value(const std::string& _name)
{
    auto* _instance = tim::settings::instance();
    if(!_instance)
    {
        return std::nullopt;
    }

    auto const _setting = _instance->find(_name);
    if(_setting == _instance->end() || !_setting->second)
    {
        return std::optional<Tp>{};
    }

    auto&& _ret = _setting->second->get<Tp>();
    return _ret.first ? std::optional<Tp>{ _ret.second } : std::optional<Tp>{};
}
}  // namespace rocprofsys::inline config
