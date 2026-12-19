// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <concepts>
#include <optional>
#include <string_view>

namespace rocprofsys::policies
{

/**
 * @brief Contract a PAPI wrapper policy must satisfy: @c wrapper, or a fake in tests.
 */
template <typename T>
concept papi_wrapper_policy =
    requires(const T::component_info_t& component, const T::event_info_t& event) {
        typename T::thread_id_fn_t;
        { T::k_ok } -> std::convertible_to<int>;
        { T::k_null } -> std::convertible_to<int>;
        { T::k_ver_current } -> std::convertible_to<int>;
        { T::k_esys } -> std::convertible_to<int>;
        { T::k_enum_first } -> std::convertible_to<int>;
        { T::k_enum_events } -> std::convertible_to<int>;
        { T::k_enum_available_presets } -> std::convertible_to<int>;
        { T::k_ntv_enum_umask } -> std::convertible_to<int>;
        { T::k_preset_mask } -> std::convertible_to<int>;
        { T::k_native_mask } -> std::convertible_to<int>;
        { T::k_max_str_len } -> std::convertible_to<int>;
        { T::k_low_level_inited } -> std::convertible_to<int>;
        { T::k_thread_level_inited } -> std::convertible_to<int>;
        std::string_view{ component.name };
        std::string_view{ component.disabled_reason };
        { component.disabled } -> std::convertible_to<int>;
        { component.attach } -> std::convertible_to<int>;
        { component.num_native_events } -> std::convertible_to<int>;
        std::string_view{ event.short_descr };
        std::string_view{ event.long_descr };
        { event.component_index } -> std::convertible_to<int>;
    } && requires(int value, int* out, long long* values, char* buffer, const char* name,
                  T::event_info_t* info, T::thread_id_fn_t id_fn, unsigned long tid) {
        { T::is_initialized() } -> std::same_as<int>;
        { T::library_init(value) } -> std::same_as<int>;
        { T::thread_init(id_fn) } -> std::same_as<int>;
        { T::register_thread() } -> std::same_as<int>;
        { T::unregister_thread() } -> std::same_as<int>;
        { T::num_components() } -> std::same_as<int>;
        {
            T::get_component_info(value)
        } -> std::same_as<const typename T::component_info_t*>;
        { T::perf_event_paranoid() } -> std::same_as<std::optional<int>>;
        { T::enum_event(out, value) } -> std::same_as<int>;
        { T::enum_cmp_event(out, value, value) } -> std::same_as<int>;
        { T::event_code_to_name(value, buffer) } -> std::same_as<int>;
        { T::event_name_to_code(name, out) } -> std::same_as<int>;
        { T::get_event_info(value, info) } -> std::same_as<int>;
        { T::create_eventset(out) } -> std::same_as<int>;
        { T::assign_eventset_component(value, value) } -> std::same_as<int>;
        { T::set_multiplex(value) } -> std::same_as<int>;
        { T::attach(value, tid) } -> std::same_as<int>;
        { T::add_named_event(value, name) } -> std::same_as<int>;
        { T::cleanup_eventset(value) } -> std::same_as<int>;
        { T::destroy_eventset(out) } -> std::same_as<int>;
        { T::start(value) } -> std::same_as<int>;
        { T::read(value, values) } -> std::same_as<int>;
        { T::stop(value, values) } -> std::same_as<int>;
        { T::shutdown() } -> std::same_as<void>;
        { T::strerror(value) } -> std::same_as<const char*>;
    };

}  // namespace rocprofsys::policies
