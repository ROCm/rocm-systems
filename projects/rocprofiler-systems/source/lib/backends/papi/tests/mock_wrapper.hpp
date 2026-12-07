// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <gmock/gmock.h>

#include <memory>

namespace rocprofsys::backends::papi::tests
{

// Field names mirror PAPI_event_info_t / PAPI_component_info_t so backend<> compiles
// against them unchanged. Nothing here includes <papi.h>: these tests build without
// PAPI installed.
struct mock_event_info_t
{
    const char* symbol          = "";
    const char* short_descr     = "";
    const char* long_descr      = "";
    const char* units           = "";
    int         component_index = 0;
};

struct mock_component_info_t
{
    const char* name                = "";
    int         disabled            = 0;
    int         default_granularity = 0;
};

/// @brief GMock target of every static call @c mock_wrapper forwards.
using mock_thread_id_fn_t = unsigned long (*)();

struct gmock_api
{
    MOCK_METHOD(int, library_init, (int version));
    MOCK_METHOD(int, thread_init, (mock_thread_id_fn_t id_fn));
    MOCK_METHOD(int, register_thread, ());
    MOCK_METHOD(int, unregister_thread, ());
    MOCK_METHOD(int, num_components, ());
    MOCK_METHOD(const mock_component_info_t*, get_component_info, (int component));
    MOCK_METHOD(int, enum_event, (int* code, int modifier));
    MOCK_METHOD(int, enum_cmp_event, (int* code, int modifier, int component));
    MOCK_METHOD(int, get_event_info, (int code, mock_event_info_t* info));
    MOCK_METHOD(int, event_name_to_code, (const char* name, int* code));
    MOCK_METHOD(int, get_event_component, (int code));
    MOCK_METHOD(int, create_eventset, (int* event_set));
    MOCK_METHOD(int, assign_eventset_component, (int event_set, int component));
    MOCK_METHOD(int, set_multiplex, (int event_set));
    MOCK_METHOD(int, add_named_event, (int event_set, const char* name));
    MOCK_METHOD(int, start, (int event_set));
    MOCK_METHOD(int, read, (int event_set, long long* values));
    MOCK_METHOD(int, stop, (int event_set, long long* values));
    MOCK_METHOD(int, cleanup_eventset, (int event_set));
    MOCK_METHOD(int, destroy_eventset, (int* event_set));
    MOCK_METHOD(const char*, strerror, (int code));
};

inline std::unique_ptr<gmock_api> g_mock_api;

/// @brief Wrapper policy whose static calls forward to @c g_mock_api.
/// Constant values are arbitrary but distinct, like PAPI's.
struct mock_wrapper
{
    using event_info_t     = mock_event_info_t;
    using component_info_t = mock_component_info_t;
    using thread_id_fn_t   = mock_thread_id_fn_t;

    static constexpr int k_ok             = 0;
    static constexpr int k_null           = -1;
    static constexpr int k_ver_current    = 0x07030000;
    static constexpr int k_enoevnt        = -7;
    static constexpr int k_edelay_init    = -26;
    static constexpr int k_enum_first     = 1;
    static constexpr int k_enum_events    = 0;
    static constexpr int k_ntv_enum_umask = 19;
    static constexpr int k_grn_thr        = 1;
    static constexpr int k_preset_mask    = static_cast<int>(0x80000000U);
    static constexpr int k_native_mask    = 0x40000000;

    static int library_init(int version) { return g_mock_api->library_init(version); }
    static int thread_init(thread_id_fn_t id_fn)
    {
        return g_mock_api->thread_init(id_fn);
    }
    static int register_thread() { return g_mock_api->register_thread(); }
    static int unregister_thread() { return g_mock_api->unregister_thread(); }
    static int num_components() { return g_mock_api->num_components(); }
    static const component_info_t* get_component_info(int component)
    {
        return g_mock_api->get_component_info(component);
    }
    static int enum_event(int* code, int modifier)
    {
        return g_mock_api->enum_event(code, modifier);
    }
    static int enum_cmp_event(int* code, int modifier, int component)
    {
        return g_mock_api->enum_cmp_event(code, modifier, component);
    }
    static int get_event_info(int code, event_info_t* info)
    {
        return g_mock_api->get_event_info(code, info);
    }
    static int event_name_to_code(const char* name, int* code)
    {
        return g_mock_api->event_name_to_code(name, code);
    }
    static int get_event_component(int code)
    {
        return g_mock_api->get_event_component(code);
    }
    static int create_eventset(int* event_set)
    {
        return g_mock_api->create_eventset(event_set);
    }
    static int assign_eventset_component(int event_set, int component)
    {
        return g_mock_api->assign_eventset_component(event_set, component);
    }
    static int set_multiplex(int event_set)
    {
        return g_mock_api->set_multiplex(event_set);
    }
    static int add_named_event(int event_set, const char* name)
    {
        return g_mock_api->add_named_event(event_set, name);
    }
    static int start(int event_set) { return g_mock_api->start(event_set); }
    static int read(int event_set, long long* values)
    {
        return g_mock_api->read(event_set, values);
    }
    static int stop(int event_set, long long* values)
    {
        return g_mock_api->stop(event_set, values);
    }
    static int cleanup_eventset(int event_set)
    {
        return g_mock_api->cleanup_eventset(event_set);
    }
    static int destroy_eventset(int* event_set)
    {
        return g_mock_api->destroy_eventset(event_set);
    }
    static const char* strerror(int code) { return g_mock_api->strerror(code); }
};

}  // namespace rocprofsys::backends::papi::tests
