// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Throwaway (deleted by the next milestone): proves backend<> compiles against a
// wrapper that satisfies papi_wrapper_policy, without <papi.h>.

#include "backends/papi/backend.hpp"
#include "policies/papi_wrapper_policy.hpp"

#include <optional>

namespace rocprofsys::backends::papi
{
namespace
{
struct stub_wrapper
{
    struct event_info_t
    {
        const char* short_descr     = "";
        const char* long_descr      = "";
        int         component_index = 0;
    };
    struct component_info_t
    {
        const char* name              = "";
        int         disabled          = 0;
        const char* disabled_reason   = "";
        int         attach            = 0;
        int         num_native_events = 0;
    };
    using thread_id_fn_t = unsigned long (*)();

    static constexpr int k_ok                     = 0;
    static constexpr int k_null                   = -1;
    static constexpr int k_ver_current            = 1;
    static constexpr int k_esys                   = -3;
    static constexpr int k_enum_first             = 1;
    static constexpr int k_enum_events            = 0;
    static constexpr int k_enum_available_presets = 3;
    static constexpr int k_ntv_enum_umask         = 4;
    static constexpr int k_preset_mask            = 1;
    static constexpr int k_native_mask            = 2;
    static constexpr int k_max_str_len            = 128;
    static constexpr int k_low_level_inited       = 1;
    static constexpr int k_thread_level_inited    = 2;

    static int                     is_initialized() noexcept { return 0; }
    static int                     library_init(int) noexcept { return k_ver_current; }
    static int                     thread_init(thread_id_fn_t) noexcept { return k_ok; }
    static int                     register_thread() noexcept { return k_ok; }
    static int                     unregister_thread() noexcept { return k_ok; }
    static int                     num_components() noexcept { return 0; }
    static const component_info_t* get_component_info(int) noexcept { return nullptr; }
    static std::optional<int>      perf_event_paranoid() { return std::nullopt; }
    static int                     enum_event(int*, int) noexcept { return k_ok; }
    static int         enum_cmp_event(int*, int, int) noexcept { return k_ok; }
    static int         event_code_to_name(int, char*) noexcept { return k_ok; }
    static int         event_name_to_code(const char*, int*) noexcept { return k_ok; }
    static int         get_event_info(int, event_info_t*) noexcept { return k_ok; }
    static int         create_eventset(int*) noexcept { return k_ok; }
    static int         assign_eventset_component(int, int) noexcept { return k_ok; }
    static int         set_multiplex(int) noexcept { return k_ok; }
    static int         attach(int, unsigned long) noexcept { return k_ok; }
    static int         add_named_event(int, const char*) noexcept { return k_ok; }
    static int         cleanup_eventset(int) noexcept { return k_ok; }
    static int         destroy_eventset(int*) noexcept { return k_ok; }
    static int         start(int) noexcept { return k_ok; }
    static int         read(int, long long*) noexcept { return k_ok; }
    static int         stop(int, long long*) noexcept { return k_ok; }
    static void        shutdown() noexcept {}
    static const char* strerror(int) noexcept { return ""; }
};

static_assert(policies::papi_wrapper_policy<stub_wrapper>);
}  // namespace

template class backend<stub_wrapper>;

}  // namespace rocprofsys::backends::papi
