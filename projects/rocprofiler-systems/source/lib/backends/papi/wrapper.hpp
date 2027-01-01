// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// The only file in the profiler that includes PAPI's public headers.
#include <papi.h>
#include <papiStdEventDefs.h>

#include <cstdint>
#include <fstream>
#include <optional>

namespace rocprofsys::backends::papi
{

/**
 * @brief 1:1 seam over the PAPI calls @c backend<Wrapper> uses.
 *
 * One method, one PAPI call, no error interpretation and no state, so the backend can
 * be tested against a fake without PAPI installed. The one exception is
 * @c perf_event_paranoid, which reads a kernel file and is a seam only so tests can
 * script it.
 *
 * Deliberately absent: PAPI_multiplex_init (it arms ITIMER_PROF, which the profiler's
 * sampling uses, and perf_event multiplexes in the kernel without it).
 */
struct wrapper
{
    using event_info_t     = PAPI_event_info_t;
    using component_info_t = PAPI_component_info_t;
    using thread_id_fn_t   = std::uint64_t (*)();

    static constexpr std::int32_t k_ok                     = PAPI_OK;
    static constexpr std::int32_t k_null                   = PAPI_NULL;
    static constexpr std::int32_t k_ver_current            = PAPI_VER_CURRENT;
    static constexpr std::int32_t k_esys                   = PAPI_ESYS;
    static constexpr std::int32_t k_enotrun                = PAPI_ENOTRUN;
    static constexpr std::int32_t k_enocmp                 = PAPI_ENOCMP;
    static constexpr std::int32_t k_enum_first             = PAPI_ENUM_FIRST;
    static constexpr std::int32_t k_enum_events            = PAPI_ENUM_EVENTS;
    static constexpr std::int32_t k_enum_available_presets = PAPI_PRESET_ENUM_AVAIL;
    static constexpr std::int32_t k_ntv_enum_umask         = PAPI_NTV_ENUM_UMASKS;
    static constexpr std::int32_t k_preset_mask =
        static_cast<std::int32_t>(PAPI_PRESET_MASK);
    static constexpr std::int32_t k_native_mask =
        static_cast<std::int32_t>(PAPI_NATIVE_MASK);
    static constexpr std::int32_t k_max_str_len         = PAPI_MAX_STR_LEN;
    static constexpr std::int32_t k_low_level_inited    = PAPI_LOW_LEVEL_INITED;
    static constexpr std::int32_t k_thread_level_inited = PAPI_THREAD_LEVEL_INITED;

    static std::int32_t is_initialized() noexcept { return PAPI_is_initialized(); }
    static std::int32_t library_init(std::int32_t version) noexcept
    {
        return PAPI_library_init(version);
    }
    static std::int32_t thread_init(thread_id_fn_t id_fn) noexcept
    {
        return PAPI_thread_init(id_fn);
    }

    static std::int32_t num_components() noexcept { return PAPI_num_components(); }
    static const component_info_t* get_component_info(std::int32_t component) noexcept
    {
        return PAPI_get_component_info(component);
    }
    static std::optional<std::int32_t> perf_event_paranoid()
    {
        std::ifstream file{ "/proc/sys/kernel/perf_event_paranoid" };
        std::int32_t  level = 0;
        if(file >> level)
        {
            return level;
        }
        return std::nullopt;
    }
    static std::int32_t enum_event(std::int32_t* code, std::int32_t modifier) noexcept
    {
        return PAPI_enum_event(code, modifier);
    }
    static std::int32_t enum_cmp_event(std::int32_t* code, std::int32_t modifier,
                                       std::int32_t component) noexcept
    {
        return PAPI_enum_cmp_event(code, modifier, component);
    }
    static std::int32_t event_code_to_name(std::int32_t code, char* name) noexcept
    {
        return PAPI_event_code_to_name(code, name);
    }
    static std::int32_t event_name_to_code(const char* name, std::int32_t* code) noexcept
    {
        return PAPI_event_name_to_code(name, code);
    }
    static std::int32_t get_event_info(std::int32_t code, event_info_t* info) noexcept
    {
        return PAPI_get_event_info(code, info);
    }

    static std::int32_t create_eventset(std::int32_t* event_set) noexcept
    {
        return PAPI_create_eventset(event_set);
    }
    static std::int32_t assign_eventset_component(std::int32_t event_set,
                                                  std::int32_t component) noexcept
    {
        return PAPI_assign_eventset_component(event_set, component);
    }
    static std::int32_t set_multiplex(std::int32_t event_set) noexcept
    {
        return PAPI_set_multiplex(event_set);
    }
    static std::int32_t attach(std::int32_t event_set, std::uint64_t tid) noexcept
    {
        return PAPI_attach(event_set, tid);
    }
    static std::int32_t add_named_event(std::int32_t event_set, const char* name) noexcept
    {
        return PAPI_add_named_event(event_set, name);
    }
    static std::int32_t cleanup_eventset(std::int32_t event_set) noexcept
    {
        return PAPI_cleanup_eventset(event_set);
    }
    static std::int32_t destroy_eventset(std::int32_t* event_set) noexcept
    {
        return PAPI_destroy_eventset(event_set);
    }
    static std::int32_t start(std::int32_t event_set) noexcept
    {
        return PAPI_start(event_set);
    }
    static std::int32_t read(std::int32_t event_set, long long* values) noexcept
    {
        return PAPI_read(event_set, values);
    }
    static std::int32_t stop(std::int32_t event_set, long long* values) noexcept
    {
        return PAPI_stop(event_set, values);
    }

    static void shutdown() noexcept { PAPI_shutdown(); }

    static const char* strerror(std::int32_t code) noexcept
    {
        return PAPI_strerror(code);
    }
};

}  // namespace rocprofsys::backends::papi
