// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// The only file in the profiler that includes PAPI's public headers.
#include <papi.h>
#include <papiStdEventDefs.h>

namespace rocprofsys::backends::papi
{

/**
 * @brief 1:1 seam over the PAPI calls @c backend<Wrapper> uses.
 *
 * One method, one PAPI call, no error interpretation and no state, so the backend can
 * be tested against a mock without PAPI installed.
 *
 * Deliberately absent: PAPI_shutdown (with the bundled PAPI it aborts with a double
 * free after PAPI_library_init) and PAPI_multiplex_init (it arms ITIMER_PROF, which the
 * profiler's sampling uses, and perf_event multiplexes in the kernel without it).
 */
struct wrapper
{
    using event_info_t     = PAPI_event_info_t;
    using component_info_t = PAPI_component_info_t;
    using thread_id_fn_t   = unsigned long (*)();

    static constexpr int k_ok             = PAPI_OK;
    static constexpr int k_null           = PAPI_NULL;
    static constexpr int k_ver_current    = PAPI_VER_CURRENT;
    static constexpr int k_enoevnt        = PAPI_ENOEVNT;
    static constexpr int k_edelay_init    = PAPI_EDELAY_INIT;
    static constexpr int k_enum_first     = PAPI_ENUM_FIRST;
    static constexpr int k_enum_events    = PAPI_ENUM_EVENTS;
    static constexpr int k_ntv_enum_umask = PAPI_NTV_ENUM_UMASKS;
    static constexpr int k_grn_thr        = PAPI_GRN_THR;
    static constexpr int k_preset_mask    = PAPI_PRESET_MASK;
    static constexpr int k_native_mask    = PAPI_NATIVE_MASK;

    static int library_init(int version) noexcept { return PAPI_library_init(version); }
    static int thread_init(thread_id_fn_t id_fn) noexcept
    {
        return PAPI_thread_init(id_fn);
    }
    static int register_thread() noexcept { return PAPI_register_thread(); }
    static int unregister_thread() noexcept { return PAPI_unregister_thread(); }

    static int num_components() noexcept { return PAPI_num_components(); }
    static const component_info_t* get_component_info(int component) noexcept
    {
        return PAPI_get_component_info(component);
    }
    static int enum_event(int* code, int modifier) noexcept
    {
        return PAPI_enum_event(code, modifier);
    }
    static int enum_cmp_event(int* code, int modifier, int component) noexcept
    {
        return PAPI_enum_cmp_event(code, modifier, component);
    }
    static int get_event_info(int code, event_info_t* info) noexcept
    {
        return PAPI_get_event_info(code, info);
    }
    static int event_name_to_code(const char* name, int* code) noexcept
    {
        return PAPI_event_name_to_code(name, code);
    }
    static int get_event_component(int code) noexcept
    {
        return PAPI_get_event_component(code);
    }

    static int create_eventset(int* event_set) noexcept
    {
        return PAPI_create_eventset(event_set);
    }
    static int assign_eventset_component(int event_set, int component) noexcept
    {
        return PAPI_assign_eventset_component(event_set, component);
    }
    static int set_multiplex(int event_set) noexcept
    {
        return PAPI_set_multiplex(event_set);
    }
    static int add_named_event(int event_set, const char* name) noexcept
    {
        return PAPI_add_named_event(event_set, name);
    }
    static int start(int event_set) noexcept { return PAPI_start(event_set); }
    static int read(int event_set, long long* values) noexcept
    {
        return PAPI_read(event_set, values);
    }
    static int stop(int event_set, long long* values) noexcept
    {
        return PAPI_stop(event_set, values);
    }
    static int cleanup_eventset(int event_set) noexcept
    {
        return PAPI_cleanup_eventset(event_set);
    }
    static int destroy_eventset(int* event_set) noexcept
    {
        return PAPI_destroy_eventset(event_set);
    }

    static const char* strerror(int code) noexcept { return PAPI_strerror(code); }
};

}  // namespace rocprofsys::backends::papi
