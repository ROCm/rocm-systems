// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#if !defined(ROCPROFSYS_DL_SOURCE)
#    define ROCPROFSYS_DL_SOURCE 1
#endif

#define ROCPROFSYS_COMMON_LIBRARY_NAME "dl"

#include <cstdint>
#include <timemory/log/color.hpp>

#define ROCPROFSYS_COMMON_LIBRARY_LOG_START                                              \
    fprintf(stderr, "%s", ::tim::log::color::info());
#define ROCPROFSYS_COMMON_LIBRARY_LOG_END fprintf(stderr, "%s", ::tim::log::color::end());

#include "common/defines.h"
#include "common/delimit.hpp"
#include "common/env_vars.hpp"
#include "common/environment.hpp"
#include "common/invoke.hpp"
#include "common/path.hpp"
#include "common/setup.hpp"
#include "common/string_utility.hpp"
#include "dl/dl.hpp"
#include "rocprofiler-systems/annotation.h"
#include "rocprofiler-systems/categories.h"
#include "rocprofiler-systems/causal_api.h"

#include <fmt/format.h>

#include <cassert>
#include <gnu/libc-version.h>
#include <link.h>
#include <linux/limits.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <rocprofiler-sdk/version.h>
#if __has_include(<rocprofiler-sdk/experimental/registration.h>)
#    include <rocprofiler-sdk/experimental/registration.h>
#else
#    include <rocprofiler-sdk/registration.h>
#endif
//--------------------------------------------------------------------------------------//

#define ROCPROFSYS_DLSYM(VARNAME, HANDLE, FUNCNAME)                                      \
    if(HANDLE)                                                                           \
    {                                                                                    \
        *(void**) (&(VARNAME)) = dlsym(HANDLE, FUNCNAME);                                \
        if((VARNAME) == nullptr && _rocprofsys_dl_verbose >= _warn_verbose)              \
        {                                                                                \
            ROCPROFSYS_COMMON_LIBRARY_LOG_START                                          \
            fprintf(stderr, "[rocprof-sys][dl][pid=%i]> %s :: %s\n", getpid(), FUNCNAME, \
                    dlerror());                                                          \
            ROCPROFSYS_COMMON_LIBRARY_LOG_END                                            \
        }                                                                                \
        else if(_rocprofsys_dl_verbose > _info_verbose)                                  \
        {                                                                                \
            ROCPROFSYS_COMMON_LIBRARY_LOG_START                                          \
            fprintf(stderr, "[rocprof-sys][dl][pid=%i]> %s :: success\n", getpid(),      \
                    FUNCNAME);                                                           \
            ROCPROFSYS_COMMON_LIBRARY_LOG_END                                            \
        }                                                                                \
    }

//--------------------------------------------------------------------------------------//

using main_func_t = int (*)(int, char**, char**);
using init_func_t = void (*)(void);

std::ostream&
operator<<(std::ostream& _os, const SpaceHandle& _handle)
{
    _os << _handle.name;
    return _os;
}

namespace rocprofsys::dl
{
namespace
{
inline int
get_rocprofsys_env()
{
    auto&& _debug = get_env(env_vars::DEBUG_MODE, false);
    return get_env(env_vars::VERBOSE, _debug ? 100 : 0);
}

inline int
get_rocprofsys_dl_env()
{
    return get_env(env_vars::DL_DEBUG, false)
               ? 100
               : get_env(env_vars::DL_VERBOSE, get_rocprofsys_env());
}

inline bool&
get_rocprofsys_is_preloaded()
{
    static bool _v = []() {
        auto&& _preload_libs = get_env("LD_PRELOAD", std::string{});
        return (_preload_libs.find("librocprof-sys-dl.so") != std::string::npos);
    }();
    return _v;
}

inline bool
get_rocprofsys_preload()
{
    static const bool _v = []() {
        auto&& _preload      = get_env(env_vars::PRELOAD, true);
        auto&& _preload_libs = get_env("LD_PRELOAD", std::string{});
        return (_preload &&
                _preload_libs.find("librocprof-sys-dl.so") != std::string::npos);
    }();
    return _v;
}

inline void
reset_rocprofsys_preload()
{
    auto&& _preload_libs = get_env("LD_PRELOAD", std::string{});
    if(_preload_libs.find("librocprof-sys-dl.so") != std::string::npos)
    {
        (void) get_rocprofsys_is_preloaded();
        (void) get_rocprofsys_preload();
    }
}

inline pid_t
get_rocprofsys_root_pid()
{
    auto const _pid = getpid();
    setenv(env_vars::ROOT_PROCESS, std::to_string(_pid).c_str(), 0);
    return get_env(env_vars::ROOT_PROCESS, _pid);
}

void
rocprofsys_preinit() ROCPROFSYS_INTERNAL_API;

void
rocprofsys_postinit(std::string exe = {}) ROCPROFSYS_INTERNAL_API;

pid_t _rocprofsys_root_pid = get_rocprofsys_root_pid();

// environment priority:
//  - ROCPROFSYS_DL_DEBUG
//  - ROCPROFSYS_DL_VERBOSE
//  - ROCPROFSYS_DEBUG
//  - ROCPROFSYS_VERBOSE
int _rocprofsys_dl_verbose = get_rocprofsys_dl_env();

// The docs for dlopen suggest that the combination of RTLD_LOCAL + RTLD_DEEPBIND
// (when available) helps ensure that the symbols in the instrumentation library
// librocprof-sys.so will use it's own symbols... not symbols that are potentially
// instrumented. However, this only applies to the symbols in librocprof-sys.so,
// which is NOT self-contained, i.e. symbols in timemory and the libs it links to
// (such as libpapi.so) are not protected by the deep-bind option. Additionally,
// it should be noted that DynInst does *NOT* add instrumentation by manipulating the
// dynamic linker (otherwise it would only be limited to shared libs) -- it manipulates
// the instructions in the binary so that a call to a function such as "main" actually
// calls "main_dyninst", which executes the instrumentation snippets around the actual
// "main" (this is the reason you need the dyninstAPI_RT library).
//
//  UPDATE:
//      Use of RTLD_DEEPBIND has been removed because it causes the dyninst
//      ProcControlAPI to segfault within pthread_cond_wait on certain executables.
//
// Here are the docs on the dlopen options used:
//
// RTLD_LAZY
//    Perform lazy binding. Only resolve symbols as the code that references them is
//    executed. If the symbol is never referenced, then it is never resolved. (Lazy
//    binding is only performed for function references; references to variables are
//    always immediately bound when the library is loaded.)
//
// RTLD_LOCAL
//    This is the converse of RTLD_GLOBAL, and the default if neither flag is specified.
//    Symbols defined in this library are not made available to resolve references in
//    subsequently loaded libraries.
//
// RTLD_DEEPBIND (since glibc 2.3.4)
//    Place the lookup scope of the symbols in this library ahead of the global scope.
//    This means that a self-contained library will use its own symbols in preference to
//    global symbols with the same name contained in libraries that have already been
//    loaded. This flag is not specified in POSIX.1-2001.
//
#if __GLIBC__ >= 2 && __GLIBC_MINOR__ >= 4
auto        _rocprofsys_dl_dlopen_flags = RTLD_LAZY | RTLD_LOCAL;
const char* _rocprofsys_dl_dlopen_descr = "RTLD_LAZY | RTLD_LOCAL";
#else
auto        _rocprofsys_dl_dlopen_flags = RTLD_LAZY | RTLD_LOCAL;
const char* _rocprofsys_dl_dlopen_descr = "RTLD_LAZY | RTLD_LOCAL";
#endif

/// This class contains function pointers for rocprof-sys's instrumentation functions
struct ROCPROFSYS_INTERNAL_API indirect
{
    /**
     * Delegating constructor that uses the default lib search paths.
     * @param _omnilib The path to the omnilib.
     * @param _causal_lib The path to the causal API library.
     * @param _dllib The path to the dllib.
     */
    ROCPROFSYS_INLINE indirect(const std::string& _omnilib,
                               const std::string& _causal_lib, const std::string& _dllib)
    : indirect{ _omnilib, _causal_lib, _dllib, common::get_default_lib_search_paths() }
    {}

    /**
     * Constructor that uses the provided lib search paths.
     * @param _omnilib The path to the omnilib.
     * @param _causal_lib The path to the causal API library.
     * @param _dllib The path to the dllib.
     * @param _lib_paths The lib search paths.
     */
    ROCPROFSYS_INLINE indirect(const std::string& _omnilib,
                               const std::string& _causal_lib, const std::string& _dllib,
                               const std::string& _lib_paths)
    : m_omnilib{ path::find_library(_omnilib, _rocprofsys_dl_verbose, _lib_paths) }
    , m_dllib{ path::find_library(_dllib, _rocprofsys_dl_verbose, _lib_paths) }
    , m_causal_api_lib{ path::find_library(_causal_lib, _rocprofsys_dl_verbose,
                                           _lib_paths) }
    {
        if(_rocprofsys_dl_verbose >= 1)
        {
            ROCPROFSYS_COMMON_LIBRARY_LOG_START
            fprintf(stderr, "[rocprof-sys][dl][pid=%i] %s resolved to '%s'\n", getpid(),
                    path::filename(_omnilib).c_str(), m_omnilib.c_str());
            fprintf(stderr, "[rocprof-sys][dl][pid=%i] %s resolved to '%s'\n", getpid(),
                    path::filename(_dllib).c_str(), m_dllib.c_str());
            fprintf(stderr, "[rocprof-sys][dl][pid=%i] %s resolved to '%s'\n", getpid(),
                    path::filename(_causal_lib).c_str(), m_causal_api_lib.c_str());
            ROCPROFSYS_COMMON_LIBRARY_LOG_END
        }

        auto const _search_paths =
            fmt::format("{}:{}", path::parent_path(_omnilib), path::parent_path(_dllib));
        common::setup_environ(_rocprofsys_dl_verbose, _search_paths, _omnilib, _dllib);

        m_omnihandle        = open(m_omnilib);
        m_causal_api_handle = open(m_causal_api_lib);
        init();
    }

    ROCPROFSYS_INLINE ~indirect() { dlclose(m_omnihandle); }

    static ROCPROFSYS_INLINE void* open(const std::string& _lib)
    {
        auto* libhandle = dlopen(_lib.c_str(), _rocprofsys_dl_dlopen_flags);

        if(libhandle)
        {
            if(_rocprofsys_dl_verbose >= 2)
            {
                ROCPROFSYS_COMMON_LIBRARY_LOG_START
                fprintf(stderr,
                        "[rocprof-sys][dl][pid=%i] dlopen(\"%s\", %s) :: success\n",
                        getpid(), _lib.c_str(), _rocprofsys_dl_dlopen_descr);
                ROCPROFSYS_COMMON_LIBRARY_LOG_END
            }
        }
        else
        {
            if(_rocprofsys_dl_verbose >= 0)
            {
                perror("dlopen");
                ROCPROFSYS_COMMON_LIBRARY_LOG_START
                fprintf(stderr, "[rocprof-sys][dl][pid=%i] dlopen(\"%s\", %s) :: %s\n",
                        getpid(), _lib.c_str(), _rocprofsys_dl_dlopen_descr, dlerror());
                ROCPROFSYS_COMMON_LIBRARY_LOG_END
            }
        }

        dlerror();  // Clear any existing error

        return libhandle;
    }

    ROCPROFSYS_INLINE void init()
    {
        if(!m_omnihandle)
        {
            m_omnihandle = open(m_omnilib);
        }

        int       _warn_verbose = 0;
        const int _info_verbose = 2;
        // Initialize all pointers
        ROCPROFSYS_DLSYM(rocprofsys_init_library_f, m_omnihandle,
                         "rocprofsys_init_library");
        ROCPROFSYS_DLSYM(rocprofsys_init_tooling_f, m_omnihandle,
                         "rocprofsys_init_tooling");
        ROCPROFSYS_DLSYM(rocprofsys_init_f, m_omnihandle, "rocprofsys_init");
        ROCPROFSYS_DLSYM(rocprofsys_finalize_f, m_omnihandle, "rocprofsys_finalize");
        ROCPROFSYS_DLSYM(rocprofsys_set_env_f, m_omnihandle, "rocprofsys_set_env");
        ROCPROFSYS_DLSYM(rocprofsys_set_mpi_f, m_omnihandle, "rocprofsys_set_mpi");
        ROCPROFSYS_DLSYM(rocprofsys_push_trace_f, m_omnihandle, "rocprofsys_push_trace");
        ROCPROFSYS_DLSYM(rocprofsys_push_trace_with_args_f, m_omnihandle,
                         "rocprofsys_push_trace_with_args");
        ROCPROFSYS_DLSYM(rocprofsys_pop_trace_f, m_omnihandle, "rocprofsys_pop_trace");
        ROCPROFSYS_DLSYM(rocprofsys_push_region_f, m_omnihandle,
                         "rocprofsys_push_region");
        ROCPROFSYS_DLSYM(rocprofsys_pop_region_f, m_omnihandle, "rocprofsys_pop_region");
        ROCPROFSYS_DLSYM(rocprofsys_push_category_region_f, m_omnihandle,
                         "rocprofsys_push_category_region");
        ROCPROFSYS_DLSYM(rocprofsys_pop_category_region_f, m_omnihandle,
                         "rocprofsys_pop_category_region");
        ROCPROFSYS_DLSYM(rocprofsys_push_category_region_python_f, m_omnihandle,
                         "rocprofsys_push_category_region_python");
        ROCPROFSYS_DLSYM(rocprofsys_pop_category_region_python_f, m_omnihandle,
                         "rocprofsys_pop_category_region_python");
        ROCPROFSYS_DLSYM(rocprofsys_register_source_f, m_omnihandle,
                         "rocprofsys_register_source");
        ROCPROFSYS_DLSYM(rocprofsys_register_coverage_f, m_omnihandle,
                         "rocprofsys_register_coverage");
        ROCPROFSYS_DLSYM(rocprofsys_progress_f, m_omnihandle, "rocprofsys_progress");
        ROCPROFSYS_DLSYM(rocprofsys_annotated_progress_f, m_omnihandle,
                         "rocprofsys_annotated_progress");
        ROCPROFSYS_DLSYM(rocprofsys_register_pause_callbacks_f, m_omnihandle,
                         "rocprofsys_external_register_pause_callbacks");

        ROCPROFSYS_DLSYM(kokkosp_print_help_f, m_omnihandle, "kokkosp_print_help");
        ROCPROFSYS_DLSYM(kokkosp_parse_args_f, m_omnihandle, "kokkosp_parse_args");
        ROCPROFSYS_DLSYM(kokkosp_declare_metadata_f, m_omnihandle,
                         "kokkosp_declare_metadata");
        ROCPROFSYS_DLSYM(kokkosp_request_tool_settings_f, m_omnihandle,
                         "kokkosp_request_tool_settings");
        ROCPROFSYS_DLSYM(kokkosp_init_library_f, m_omnihandle, "kokkosp_init_library");
        ROCPROFSYS_DLSYM(kokkosp_finalize_library_f, m_omnihandle,
                         "kokkosp_finalize_library");
        ROCPROFSYS_DLSYM(kokkosp_begin_parallel_for_f, m_omnihandle,
                         "kokkosp_begin_parallel_for");
        ROCPROFSYS_DLSYM(kokkosp_end_parallel_for_f, m_omnihandle,
                         "kokkosp_end_parallel_for");
        ROCPROFSYS_DLSYM(kokkosp_begin_parallel_reduce_f, m_omnihandle,
                         "kokkosp_begin_parallel_reduce");
        ROCPROFSYS_DLSYM(kokkosp_end_parallel_reduce_f, m_omnihandle,
                         "kokkosp_end_parallel_reduce");
        ROCPROFSYS_DLSYM(kokkosp_begin_parallel_scan_f, m_omnihandle,
                         "kokkosp_begin_parallel_scan");
        ROCPROFSYS_DLSYM(kokkosp_end_parallel_scan_f, m_omnihandle,
                         "kokkosp_end_parallel_scan");
        ROCPROFSYS_DLSYM(kokkosp_begin_fence_f, m_omnihandle, "kokkosp_begin_fence");
        ROCPROFSYS_DLSYM(kokkosp_end_fence_f, m_omnihandle, "kokkosp_end_fence");
        ROCPROFSYS_DLSYM(kokkosp_push_profile_region_f, m_omnihandle,
                         "kokkosp_push_profile_region");
        ROCPROFSYS_DLSYM(kokkosp_pop_profile_region_f, m_omnihandle,
                         "kokkosp_pop_profile_region");
        ROCPROFSYS_DLSYM(kokkosp_create_profile_section_f, m_omnihandle,
                         "kokkosp_create_profile_section");
        ROCPROFSYS_DLSYM(kokkosp_destroy_profile_section_f, m_omnihandle,
                         "kokkosp_destroy_profile_section");
        ROCPROFSYS_DLSYM(kokkosp_start_profile_section_f, m_omnihandle,
                         "kokkosp_start_profile_section");
        ROCPROFSYS_DLSYM(kokkosp_stop_profile_section_f, m_omnihandle,
                         "kokkosp_stop_profile_section");
        ROCPROFSYS_DLSYM(kokkosp_allocate_data_f, m_omnihandle, "kokkosp_allocate_data");
        ROCPROFSYS_DLSYM(kokkosp_deallocate_data_f, m_omnihandle,
                         "kokkosp_deallocate_data");
        ROCPROFSYS_DLSYM(kokkosp_begin_deep_copy_f, m_omnihandle,
                         "kokkosp_begin_deep_copy");
        ROCPROFSYS_DLSYM(kokkosp_end_deep_copy_f, m_omnihandle, "kokkosp_end_deep_copy");
        ROCPROFSYS_DLSYM(kokkosp_profile_event_f, m_omnihandle, "kokkosp_profile_event");
        ROCPROFSYS_DLSYM(kokkosp_dual_view_sync_f, m_omnihandle,
                         "kokkosp_dual_view_sync");
        ROCPROFSYS_DLSYM(kokkosp_dual_view_modify_f, m_omnihandle,
                         "kokkosp_dual_view_modify");

        ROCPROFSYS_DLSYM(rocprofiler_configure_f, m_omnihandle, "rocprofiler_configure");
#if ROCPROFILER_VERSION >= 10200
        ROCPROFSYS_DLSYM(rocprofiler_configure_attach_f, m_omnihandle,
                         "rocprofiler_configure_attach");
#endif

#if ROCPROFSYS_USE_OMPT == 0
        _warn_verbose = 5;
#else
        ROCPROFSYS_DLSYM(ompt_start_tool_f, m_omnihandle, "ompt_start_tool");
#endif

        if(!m_causal_api_handle)
        {
            m_causal_api_handle = open(m_causal_api_lib);
        }
        _warn_verbose = 0;
        ROCPROFSYS_DLSYM(rocprofsys_causal_register_callbacks_f, m_causal_api_handle,
                         "rocprofsys_causal_register_callbacks");

        if(rocprofsys_causal_register_callbacks_f)
        {
            rocprofsys_causal_callbacks_t _cb = {};
            _cb.begin                         = &rocprofsys_causal_begin_dl;
            _cb.end                           = &rocprofsys_causal_end_dl;
            _cb.progress                      = &rocprofsys_causal_progress_dl;
            _cb.annotated_progress            = &rocprofsys_causal_annotated_progress_dl;
            (*rocprofsys_causal_register_callbacks_f)(_cb);
        }
    }

public:
    using causal_cb_t = rocprofsys_causal_callbacks_t;

    // librocprof-sys functions
    void (*rocprofsys_init_library_f)(void)                                    = nullptr;
    void (*rocprofsys_init_tooling_f)(void)                                    = nullptr;
    void (*rocprofsys_init_f)(const char*, bool, const char*)                  = nullptr;
    void (*rocprofsys_finalize_f)(void)                                        = nullptr;
    void (*rocprofsys_set_env_f)(const char*, const char*)                     = nullptr;
    void (*rocprofsys_set_mpi_f)(bool)                                         = nullptr;
    void (*rocprofsys_register_source_f)(const char*, const char*, size_t, size_t,
                                         const char*)                          = nullptr;
    void (*rocprofsys_register_coverage_f)(const char*, const char*, size_t)   = nullptr;
    void (*rocprofsys_push_trace_f)(const char*)                               = nullptr;
    void (*rocprofsys_push_trace_with_args_f)(const char*, const char*)        = nullptr;
    void (*rocprofsys_pop_trace_f)(const char*)                                = nullptr;
    int (*rocprofsys_push_region_f)(const char*)                               = nullptr;
    int (*rocprofsys_pop_region_f)(const char*)                                = nullptr;
    int (*rocprofsys_push_category_region_f)(rocprofsys_category_t, const char*,
                                             rocprofsys_annotation_t*, size_t) = nullptr;
    int (*rocprofsys_pop_category_region_f)(rocprofsys_category_t, const char*,
                                            rocprofsys_annotation_t*, size_t)  = nullptr;
    int (*rocprofsys_push_category_region_python_f)(const char*, rocprofsys_annotation_t*,
                                                    size_t)                    = nullptr;
    int (*rocprofsys_pop_category_region_python_f)(const char*, rocprofsys_annotation_t*,
                                                   size_t)                     = nullptr;
    void (*rocprofsys_progress_f)(const char*)                                 = nullptr;
    void (*rocprofsys_annotated_progress_f)(const char*, rocprofsys_annotation_t*,
                                            size_t)                            = nullptr;
    void (*rocprofsys_register_pause_callbacks_f)(void (*)(), void (*)())      = nullptr;

    // librocprof-sys-causal-api functions
    void (*rocprofsys_causal_register_callbacks_f)(causal_cb_t) = nullptr;

    // KokkosP functions
    void (*kokkosp_print_help_f)(char*)                                        = nullptr;
    void (*kokkosp_parse_args_f)(int, char**)                                  = nullptr;
    void (*kokkosp_declare_metadata_f)(const char*, const char*)               = nullptr;
    void (*kokkosp_request_tool_settings_f)(const std::uint32_t,
                                            Kokkos_Tools_ToolSettings*)        = nullptr;
    void (*kokkosp_init_library_f)(const int, const std::uint64_t, const std::uint32_t,
                                   void*)                                      = nullptr;
    void (*kokkosp_finalize_library_f)()                                       = nullptr;
    void (*kokkosp_begin_parallel_for_f)(const char*, std::uint32_t,
                                         std::uint64_t*)                       = nullptr;
    void (*kokkosp_end_parallel_for_f)(std::uint64_t)                          = nullptr;
    void (*kokkosp_begin_parallel_reduce_f)(const char*, std::uint32_t,
                                            std::uint64_t*)                    = nullptr;
    void (*kokkosp_end_parallel_reduce_f)(std::uint64_t)                       = nullptr;
    void (*kokkosp_begin_parallel_scan_f)(const char*, std::uint32_t,
                                          std::uint64_t*)                      = nullptr;
    void (*kokkosp_end_parallel_scan_f)(std::uint64_t)                         = nullptr;
    void (*kokkosp_begin_fence_f)(const char*, std::uint32_t, std::uint64_t*)  = nullptr;
    void (*kokkosp_end_fence_f)(std::uint64_t)                                 = nullptr;
    void (*kokkosp_push_profile_region_f)(const char*)                         = nullptr;
    void (*kokkosp_pop_profile_region_f)()                                     = nullptr;
    void (*kokkosp_create_profile_section_f)(const char*, std::uint32_t*)      = nullptr;
    void (*kokkosp_destroy_profile_section_f)(std::uint32_t)                   = nullptr;
    void (*kokkosp_start_profile_section_f)(std::uint32_t)                     = nullptr;
    void (*kokkosp_stop_profile_section_f)(std::uint32_t)                      = nullptr;
    void (*kokkosp_allocate_data_f)(const SpaceHandle, const char*, const void* const,
                                    const std::uint64_t)                       = nullptr;
    void (*kokkosp_deallocate_data_f)(const SpaceHandle, const char*, const void* const,
                                      const std::uint64_t)                     = nullptr;
    void (*kokkosp_begin_deep_copy_f)(SpaceHandle, const char*, const void*, SpaceHandle,
                                      const char*, const void*, std::uint64_t) = nullptr;
    void (*kokkosp_end_deep_copy_f)()                                          = nullptr;
    void (*kokkosp_profile_event_f)(const char*)                               = nullptr;
    void (*kokkosp_dual_view_sync_f)(const char*, const void* const, bool)     = nullptr;
    void (*kokkosp_dual_view_modify_f)(const char*, const void* const, bool)   = nullptr;

    rocprofiler_tool_configure_result_t* (*rocprofiler_configure_f)(
        std::uint32_t, const char*, std::uint32_t, rocprofiler_client_id_t*) = nullptr;
#if ROCPROFILER_VERSION >= 10200
    rocprofiler_tool_configure_attach_result_t* (*rocprofiler_configure_attach_f)(
        std::uint32_t, const char*, std::uint32_t, rocprofiler_client_id_t*) = nullptr;
#endif

    // OpenMP functions
#if defined(ROCPROFSYS_USE_OMPT) && ROCPROFSYS_USE_OMPT > 0
    ompt_start_tool_result_t* (*ompt_start_tool_f)(unsigned int, const char*);
#endif

    auto get_omni_library() const { return m_omnilib; }
    auto get_dl_library() const { return m_dllib; }

private:
    void*       m_omnihandle        = nullptr;
    void*       m_causal_api_handle = nullptr;
    std::string m_omnilib;
    std::string m_dllib;
    std::string m_causal_api_lib;
};

// Thread-local flag: set to true inside get_indirect() just before its
// static-init guard for s_instance locks, so rocprofsys_preload() can detect
// and skip a re-entrant call on the same thread.
thread_local bool g_get_indirect_in_progress = false;

inline indirect&
get_indirect() ROCPROFSYS_INTERNAL_API;

indirect&
get_indirect()
{
    rocprofsys_preinit_library();

    static auto const k_libomni = get_env(env_vars::LIBRARY, "librocprof-sys.so");
    static auto const k_libcausal =
        get_env(env_vars::CAUSAL_API_LIBRARY, "librocprof-sys-causal-api.so");
    static auto const k_libdlib = get_env(env_vars::DL_LIBRARY, "librocprof-sys-dl.so");
    g_get_indirect_in_progress  = true;
    static auto* s_instance     = new indirect{ k_libomni, k_libcausal, k_libdlib };
    g_get_indirect_in_progress  = false;
    return *s_instance;
}

auto&
get_inited()
{
    static bool* _v = new bool{ false };
    return *_v;
}

auto&
get_finied()
{
    static bool* _v = new bool{ false };
    return *_v;
}

auto&
get_active()
{
    static bool* _v = new bool{ false };
    return *_v;
}

auto&
get_enabled()
{
    static auto* _v = new std::atomic<bool>{ get_env(env_vars::INIT_ENABLED, true) };
    return *_v;
}

auto&
get_thread_enabled()
{
    static thread_local bool _v = get_enabled();
    return _v;
}

auto&
get_thread_count()
{
    static thread_local std::int64_t _v = 0;
    return _v;
}

auto&
get_thread_status()
{
    static thread_local bool _v = false;
    return _v;
}

instrument_mode&
get_instrumented()
{
    static auto s_instrumented =
        get_env(env_vars::INSTRUMENT_MODE, instrument_mode::none);
    return s_instrumented;
}

// ensure finalization is called
bool _rocprofsys_dl_fini = (std::atexit([]() {
                                if(get_active())
                                {
                                    rocprofsys_finalize();
                                }
                            }),
                            true);
}  // namespace
}  // namespace rocprofsys::dl

//--------------------------------------------------------------------------------------//

#define ROCPROFSYS_DL_INVOKE(...)                                                        \
    ::rocprofsys::common::invoke(__FUNCTION__, ::rocprofsys::dl::_rocprofsys_dl_verbose, \
                                 (::rocprofsys::dl::get_thread_status() = false),        \
                                 __VA_ARGS__)

#define ROCPROFSYS_DL_IGNORE(...)                                                        \
    ::rocprofsys::common::ignore(__FUNCTION__, ::rocprofsys::dl::_rocprofsys_dl_verbose, \
                                 __VA_ARGS__)

#define ROCPROFSYS_DL_INVOKE_STATUS(STATUS, ...)                                         \
    ::rocprofsys::common::invoke(__FUNCTION__, ::rocprofsys::dl::_rocprofsys_dl_verbose, \
                                 STATUS, __VA_ARGS__)

#define ROCPROFSYS_DL_LOG(LEVEL, ...)                                                    \
    if(::rocprofsys::dl::_rocprofsys_dl_verbose >= LEVEL)                                \
    {                                                                                    \
        fflush(stderr);                                                                  \
        ROCPROFSYS_COMMON_LIBRARY_LOG_START                                              \
        fprintf(stderr, "[rocprof-sys][" ROCPROFSYS_COMMON_LIBRARY_NAME "][%i] ",        \
                getpid());                                                               \
        fprintf(stderr, __VA_ARGS__);                                                    \
        ROCPROFSYS_COMMON_LIBRARY_LOG_END                                                \
        fflush(stderr);                                                                  \
    }

using rocprofsys::dl::get_indirect;
namespace dl = rocprofsys::dl;

extern "C"
{
    void rocprofsys_preinit_library(void)
    {
        if(rocprofsys::common::get_env(rocprofsys::env_vars::MONOCHROME,
                                       tim::log::monochrome()))
        {
            tim::log::monochrome() = true;
        }
    }

    int rocprofsys_preload_library(void)
    {
        return ::rocprofsys::dl::get_rocprofsys_preload() ? 1 : 0;
    }

    void rocprofsys_init_library(void)
    {
        ROCPROFSYS_DL_INVOKE(get_indirect().rocprofsys_init_library_f);
    }

    void rocprofsys_init_tooling(void)
    {
        ROCPROFSYS_DL_INVOKE(get_indirect().rocprofsys_init_tooling_f);
    }

    void rocprofsys_init(const char* a, bool b, const char* c)
    {
        if(dl::get_inited() && dl::get_finied())
        {
            ROCPROFSYS_DL_LOG(2, "%s(%s) ignored :: already initialized and finalized\n",
                              __FUNCTION__,
                              fmt::format(R"("{}", "{}", "{}")", a, b, c).c_str());
            return;
        }
        if(dl::get_inited() && dl::get_active())
        {
            ROCPROFSYS_DL_LOG(2, "%s(%s) ignored :: already initialized and active\n",
                              __FUNCTION__,
                              fmt::format(R"("{}", "{}", "{}")", a, b, c).c_str());
            return;
        }

        if(dl::get_instrumented() < dl::instrument_mode::python_profile)
        {
            dl::rocprofsys_preinit();
        }

        bool invoked = false;
        ROCPROFSYS_DL_INVOKE_STATUS(invoked, get_indirect().rocprofsys_init_f, a, b, c);

        if(invoked)
        {
            dl::get_active()           = true;
            dl::get_inited()           = true;
            dl::_rocprofsys_dl_verbose = dl::get_rocprofsys_dl_env();

            if(dl::get_instrumented() >= dl::instrument_mode::none &&
               dl::get_instrumented() < dl::instrument_mode::python_profile)
            {
                dl::rocprofsys_postinit(c ? std::string{ c } : std::string{});
            }
        }
    }

    void rocprofsys_finalize(void)
    {
        if(dl::get_inited() && dl::get_finied())
        {
            ROCPROFSYS_DL_LOG(2, "%s() ignored :: already initialized and finalized\n",
                              __FUNCTION__);
            return;
        }

        if(dl::get_finied() && !dl::get_active())
        {
            ROCPROFSYS_DL_LOG(2, "%s() ignored :: already finalized but not active\n",
                              __FUNCTION__);
            return;
        }

        bool invoked = false;
        ROCPROFSYS_DL_INVOKE_STATUS(invoked, get_indirect().rocprofsys_finalize_f);
        if(invoked)
        {
            dl::get_active() = false;
            dl::get_finied() = true;
        }
    }

    void rocprofsys_push_trace(const char* name)
    {
        if(!dl::get_active())
        {
            return;
        }
        if(dl::get_thread_enabled())
        {
            ROCPROFSYS_DL_INVOKE(get_indirect().rocprofsys_push_trace_f, name);
        }
        else
        {
            ++dl::get_thread_count();
        }
    }

    void rocprofsys_push_trace_with_args(const char* name, const char* serialized_args)
    {
        if(!dl::get_active())
        {
            return;
        }
        if(dl::get_thread_enabled())
        {
            if(get_indirect().rocprofsys_push_trace_with_args_f)
            {
                ROCPROFSYS_DL_INVOKE(get_indirect().rocprofsys_push_trace_with_args_f,
                                     name, serialized_args);
            }
            else
            {
                ROCPROFSYS_DL_INVOKE(get_indirect().rocprofsys_push_trace_f, name);
            }
        }
        else
        {
            ++dl::get_thread_count();
        }
    }

    void rocprofsys_pop_trace(const char* name)
    {
        if(!dl::get_active())
        {
            return;
        }
        if(dl::get_thread_enabled())
        {
            ROCPROFSYS_DL_INVOKE(get_indirect().rocprofsys_pop_trace_f, name);
        }
        else
        {
            if(dl::get_thread_count()-- == 0)
            {
                dl::get_thread_enabled() = true;
            }
        }
    }

    int rocprofsys_push_region(const char* name)
    {
        if(!dl::get_active())
        {
            return 0;
        }
        if(dl::get_thread_enabled())
        {
            return ROCPROFSYS_DL_INVOKE(get_indirect().rocprofsys_push_region_f, name);
        }

        ++dl::get_thread_count();

        return 0;
    }

    int rocprofsys_pop_region(const char* name)
    {
        if(!dl::get_active())
        {
            return 0;
        }
        if(dl::get_thread_enabled())
        {
            return ROCPROFSYS_DL_INVOKE(get_indirect().rocprofsys_pop_region_f, name);
        }

        if(dl::get_thread_count()-- == 0)
        {
            dl::get_thread_enabled() = true;
        }

        return 0;
    }

    int rocprofsys_push_category_region(rocprofsys_category_t _category, const char* name,
                                        rocprofsys_annotation_t* _annotations,
                                        size_t                   _annotation_count)
    {
        if(!dl::get_active())
        {
            return 0;
        }
        if(dl::get_thread_enabled())
        {
            return ROCPROFSYS_DL_INVOKE(get_indirect().rocprofsys_push_category_region_f,
                                        _category, name, _annotations, _annotation_count);
        }

        ++dl::get_thread_count();

        return 0;
    }

    int rocprofsys_pop_category_region(rocprofsys_category_t _category, const char* name,
                                       rocprofsys_annotation_t* _annotations,
                                       size_t                   _annotation_count)
    {
        if(!dl::get_active())
        {
            return 0;
        }
        if(dl::get_thread_enabled())
        {
            return ROCPROFSYS_DL_INVOKE(get_indirect().rocprofsys_pop_category_region_f,
                                        _category, name, _annotations, _annotation_count);
        }

        ++dl::get_thread_count();

        return 0;
    }

    int rocprofsys_push_category_region_python(const char*              name,
                                               rocprofsys_annotation_t* _annotations,
                                               size_t                   _annotation_count)
    {
        if(!dl::get_active())
        {
            return 0;
        }
        if(dl::get_thread_enabled())
        {
            return ROCPROFSYS_DL_INVOKE(
                get_indirect().rocprofsys_push_category_region_python_f, name,
                _annotations, _annotation_count);
        }
        ++dl::get_thread_count();
        return 0;
    }

    int rocprofsys_pop_category_region_python(const char*              name,
                                              rocprofsys_annotation_t* _annotations,
                                              size_t                   _annotation_count)
    {
        if(!dl::get_active())
        {
            return 0;
        }
        if(dl::get_thread_enabled())
        {
            return ROCPROFSYS_DL_INVOKE(
                get_indirect().rocprofsys_pop_category_region_python_f, name,
                _annotations, _annotation_count);
        }
        ++dl::get_thread_count();
        return 0;
    }

    void rocprofsys_set_env(const char* a, const char* b)
    {
        if(dl::get_inited() && dl::get_active())
        {
            ROCPROFSYS_DL_IGNORE(2, "already initialized and active", a, b);
            return;
        }
        ROCPROFSYS_DL_LOG(2, "%s(%s, %s)\n", __FUNCTION__, a, b);
        setenv(a, b, 0);
        // ROCPROFSYS_DL_INVOKE(get_indirect().rocprofsys_set_env_f, a, b);
    }

    void rocprofsys_set_mpi(bool a)
    {
        if(dl::get_inited() && dl::get_active())
        {
            ROCPROFSYS_DL_IGNORE(2, "already initialized and active", a);
            return;
        }
        ROCPROFSYS_DL_INVOKE(get_indirect().rocprofsys_set_mpi_f, a);
    }

    void rocprofsys_register_source(const char* file, const char* func, size_t line,
                                    size_t address, const char* source)
    {
        ROCPROFSYS_DL_LOG(3, "%s(\"%s\", \"%s\", %zu, %zu, \"%s\")\n", __FUNCTION__, file,
                          func, line, address, source);
        ROCPROFSYS_DL_INVOKE(get_indirect().rocprofsys_register_source_f, file, func,
                             line, address, source);
    }

    void rocprofsys_register_coverage(const char* file, const char* func, size_t address)
    {
        ROCPROFSYS_DL_INVOKE(get_indirect().rocprofsys_register_coverage_f, file, func,
                             address);
    }

    int rocprofsys_causal_begin_dl(const char* name)
    {
        if(!dl::get_active())
        {
            return 0;
        }
        return ROCPROFSYS_DL_INVOKE(get_indirect().rocprofsys_push_region_f, name);
    }

    int rocprofsys_causal_end_dl(const char* name)
    {
        if(!dl::get_active())
        {
            return 0;
        }
        return ROCPROFSYS_DL_INVOKE(get_indirect().rocprofsys_pop_region_f, name);
    }

    int rocprofsys_causal_progress_dl(const char* name)
    {
        ROCPROFSYS_DL_INVOKE(get_indirect().rocprofsys_progress_f, name);
        return 0;
    }

    int rocprofsys_causal_annotated_progress_dl(const char*              name,
                                                rocprofsys_annotation_t* _annotations,
                                                size_t _annotation_count)
    {
        ROCPROFSYS_DL_INVOKE(get_indirect().rocprofsys_annotated_progress_f, name,
                             _annotations, _annotation_count);
        return 0;
    }

    void rocprofsys_progress(const char* _name)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().rocprofsys_progress_f, _name);
    }

    void rocprofsys_annotated_progress(const char*              _name,
                                       rocprofsys_annotation_t* _annotations,
                                       size_t                   _annotation_count)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().rocprofsys_annotated_progress_f, _name,
                                    _annotations, _annotation_count);
    }

    void rocprofsys_external_register_pause_callbacks(void (*pause_fn)(),
                                                      void (*resume_fn)())
    {
        ROCPROFSYS_DL_INVOKE(get_indirect().rocprofsys_register_pause_callbacks_f,
                             pause_fn, resume_fn);
    }

    void rocprofsys_set_instrumented(int _mode)
    {
        ROCPROFSYS_DL_LOG(2, "%s(%i)\n", __FUNCTION__, _mode);
        auto const _mode_v = static_cast<dl::instrument_mode>(_mode);
        if(_mode_v < dl::instrument_mode::none || _mode_v >= dl::instrument_mode::last)
        {
            ROCPROFSYS_DL_LOG(-127,
                              "%s(mode=%i) invoked with invalid instrumentation mode. "
                              "mode should be %i >= mode < %i\n",
                              __FUNCTION__, _mode,
                              static_cast<int>(dl::instrument_mode::none),
                              static_cast<int>(dl::instrument_mode::last));
        }
        dl::get_instrumented() = _mode_v;
    }

    //----------------------------------------------------------------------------------//
    //
    //      KokkosP
    //
    //----------------------------------------------------------------------------------//

    void kokkosp_print_help(char* argv0)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_print_help_f, argv0);
    }

    void kokkosp_parse_args(int argc, char** argv)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_parse_args_f, argc, argv);
    }

    void kokkosp_declare_metadata(const char* key, const char* value)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_declare_metadata_f, key,
                                    value);
    }

    void kokkosp_request_tool_settings(const std::uint32_t        version,
                                       Kokkos_Tools_ToolSettings* settings)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_request_tool_settings_f,
                                    version, settings);
    }

    void kokkosp_init_library(const int loadSeq, const std::uint64_t interfaceVer,
                              const std::uint32_t devInfoCount, void* deviceInfo)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_init_library_f, loadSeq,
                                    interfaceVer, devInfoCount, deviceInfo);
    }

    void kokkosp_finalize_library()
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_finalize_library_f);
    }

    void kokkosp_begin_parallel_for(const char* name, std::uint32_t devid,
                                    std::uint64_t* kernid)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_begin_parallel_for_f, name,
                                    devid, kernid);
    }

    void kokkosp_end_parallel_for(std::uint64_t kernid)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_end_parallel_for_f, kernid);
    }

    void kokkosp_begin_parallel_reduce(const char* name, std::uint32_t devid,
                                       std::uint64_t* kernid)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_begin_parallel_reduce_f, name,
                                    devid, kernid);
    }

    void kokkosp_end_parallel_reduce(std::uint64_t kernid)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_end_parallel_reduce_f, kernid);
    }

    void kokkosp_begin_parallel_scan(const char* name, std::uint32_t devid,
                                     std::uint64_t* kernid)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_begin_parallel_scan_f, name,
                                    devid, kernid);
    }

    void kokkosp_end_parallel_scan(std::uint64_t kernid)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_end_parallel_scan_f, kernid);
    }

    void kokkosp_begin_fence(const char* name, std::uint32_t devid, std::uint64_t* kernid)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_begin_fence_f, name, devid,
                                    kernid);
    }

    void kokkosp_end_fence(std::uint64_t kernid)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_end_fence_f, kernid);
    }

    void kokkosp_push_profile_region(const char* name)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_push_profile_region_f, name);
    }

    void kokkosp_pop_profile_region()
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_pop_profile_region_f);
    }

    void kokkosp_create_profile_section(const char* name, std::uint32_t* secid)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_create_profile_section_f, name,
                                    secid);
    }

    void kokkosp_destroy_profile_section(std::uint32_t secid)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_destroy_profile_section_f,
                                    secid);
    }

    void kokkosp_start_profile_section(std::uint32_t secid)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_start_profile_section_f,
                                    secid);
    }

    void kokkosp_stop_profile_section(std::uint32_t secid)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_stop_profile_section_f, secid);
    }

    void kokkosp_allocate_data(const SpaceHandle space, const char* label,
                               const void* const ptr, const std::uint64_t size)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_allocate_data_f, space, label,
                                    ptr, size);
    }

    void kokkosp_deallocate_data(const SpaceHandle space, const char* label,
                                 const void* const ptr, const std::uint64_t size)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_deallocate_data_f, space,
                                    label, ptr, size);
    }

    void kokkosp_begin_deep_copy(SpaceHandle dst_handle, const char* dst_name,
                                 const void* dst_ptr, SpaceHandle src_handle,
                                 const char* src_name, const void* src_ptr,
                                 std::uint64_t size)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_begin_deep_copy_f, dst_handle,
                                    dst_name, dst_ptr, src_handle, src_name, src_ptr,
                                    size);
    }

    void kokkosp_end_deep_copy()
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_end_deep_copy_f);
    }

    void kokkosp_profile_event(const char* name)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_profile_event_f, name);
    }

    void kokkosp_dual_view_sync(const char* label, const void* const data, bool is_device)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_dual_view_sync_f, label, data,
                                    is_device);
    }

    void kokkosp_dual_view_modify(const char* label, const void* const data,
                                  bool is_device)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().kokkosp_dual_view_modify_f, label,
                                    data, is_device);
    }

    //----------------------------------------------------------------------------------//
    //
    //      ROCm
    //
    //----------------------------------------------------------------------------------//

    rocprofiler_tool_configure_result_t* rocprofiler_configure(
        std::uint32_t version, const char* runtime_version, std::uint32_t priority,
        rocprofiler_client_id_t* client_id)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().rocprofiler_configure_f, version,
                                    runtime_version, priority, client_id);
    }

#if ROCPROFILER_VERSION >= 10200
    rocprofiler_tool_configure_attach_result_t* rocprofiler_configure_attach(
        std::uint32_t version, const char* runtime_version, std::uint32_t priority,
        rocprofiler_client_id_t* client_id)
    {
        return ROCPROFSYS_DL_INVOKE(get_indirect().rocprofiler_configure_attach_f,
                                    version, runtime_version, priority, client_id);
    }
#endif

    //----------------------------------------------------------------------------------//
    //
    //      OMPT
    //
    //----------------------------------------------------------------------------------//
#if ROCPROFSYS_USE_OMPT > 0
    ompt_start_tool_result_t* ompt_start_tool(unsigned int omp_version,
                                              const char*  runtime_version)
    {
        // rocprofiler_ompt_start_tool() (called via ompt_start_tool_f) checks
        // rocprofiler::registration::get_init_status() and returns NULL if the
        // SDK has not been configured yet via rocprofiler_configure().
        //
        // ompt_start_tool() is invoked from ompt_libomp_connect() which is called
        // from the binary's DT_INIT_ARRAY (__tgt_register_lib -> initRuntime ->
        // connectLibrary).  At this point the first HSA API call (which normally
        // triggers rocprofiler_configure()) has not happened yet, so the SDK is
        // unconfigured.  rocprofiler_ompt_start_tool() would return NULL, libomp
        // would set ompt_enabled=0, and all target_emi/target_submit_emi callbacks
        // would be permanently lost.
        //
        // Fix: call rocprofiler_force_configure(rocprofiler_configure) now to
        // drive the SDK configuration path before forwarding to the real tool.
        // rocprofiler_configure (librocprof-sys.so) registers tracing services
        // with the SDK without calling any OMP functions, so this is safe even
        // though we are inside libomp's serial-init lock.
        {
            // librocprofiler-sdk.so is loaded as a DT_NEEDED dep of librocprof-sys.so
            // which is opened with RTLD_LOCAL.  Its symbols are therefore NOT visible
            // via RTLD_DEFAULT.  Obtain the librocprof-sys.so handle via RTLD_NOLOAD
            // to reach rocprofiler_force_configure inside its deps.
            const auto& omnilib = get_indirect().get_omni_library();
            if(!omnilib.empty())
            {
                void* handle = dlopen(omnilib.c_str(), RTLD_NOLOAD | RTLD_LAZY);
                if(handle)
                {
                    using configure_func_t  = void* (*)(unsigned int, void*, unsigned int, void*, void*);
                    using force_configure_t = int (*)(configure_func_t);
                    auto* configure    = reinterpret_cast<configure_func_t>(
                        dlsym(handle, "rocprofiler_configure"));
                    auto* force_config = reinterpret_cast<force_configure_t>(
                        dlsym(handle, "rocprofiler_force_configure"));
                    if(force_config && configure)
                        force_config(configure);
                    dlclose(handle);
                }
            }
        }
        return ROCPROFSYS_DL_INVOKE(get_indirect().ompt_start_tool_f, omp_version,
                                    runtime_version);
    }
#endif

}

namespace rocprofsys::dl
{
namespace
{
bool
rocprofsys_preload() ROCPROFSYS_INTERNAL_API;

std::vector<std::string>
get_link_map(const char*,
             std::vector<int>&& = { (RTLD_LAZY | RTLD_NOLOAD) }) ROCPROFSYS_INTERNAL_API;

const char*
get_default_mode() ROCPROFSYS_INTERNAL_API;

void
verify_instrumented_preloaded() ROCPROFSYS_INTERNAL_API;

std::vector<std::string>
get_link_map(const char* _name, std::vector<int>&& _open_modes)
{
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

    auto _chain = std::vector<std::string>{};
    if(_handle)
    {
        struct link_map* _link_map = nullptr;
        dlinfo(_handle, RTLD_DI_LINKMAP, &_link_map);
        struct link_map const* _next = _link_map->l_next;
        while(_next)
        {
            if(_next->l_name != nullptr && !std::string_view{ _next->l_name }.empty())
            {
                _chain.emplace_back(_next->l_name);
            }
            _next = _next->l_next;
        }

        if(!_noload)
        {
            dlclose(_handle);
        }
    }
    return _chain;
}

const char*
get_default_mode()
{
    if(get_env(env_vars::USE_CAUSAL, false))
    {
        return "causal";
    }

    auto const _link_map = get_link_map(nullptr);
    for(const auto& itr : _link_map)
    {
        if(itr.find("librocprof-sys-rt.so") != std::string::npos ||
           itr.find("libdyninstAPI_RT.so") != std::string::npos)
        {
            return "trace";
        }
    }

    return "sampling";
}

void
rocprofsys_preinit()
{
    switch(get_instrumented())
    {
        case instrument_mode::none:
        case instrument_mode::binary_rewrite:
        case instrument_mode::process_create:
        {
            auto const _use_mpip = get_env(env_vars::USE_MPIP, false);
            auto const _use_mpi  = get_env(env_vars::USE_MPI, _use_mpip);
            auto const _causal   = get_env(env_vars::USE_CAUSAL, false);
            auto const _mode     = get_env(env_vars::MODE, get_default_mode());

            if(_use_mpi && !(_causal && _mode == "causal"))
            {
                // only make this call if true bc otherwise, if
                // false, it will disable the MPIP component and
                // we may intercept the MPI init call later.
                // If _use_mpi defaults to true above, calling this
                // will override can current env or config value for
                // ROCPROFSYS_USE_PID.
                rocprofsys_set_mpi(_use_mpi);
            }
            break;
        }
        case instrument_mode::python_profile:
        case instrument_mode::last: break;
    }
}

void
rocprofsys_postinit(std::string _exe)
{
    const instrument_mode instrumentMode = get_instrumented();

    switch(instrumentMode)
    {
        case instrument_mode::none:
        case instrument_mode::binary_rewrite:
        case instrument_mode::process_create:
        {
            if(_exe.empty())
            {
                _exe = path::read_symlink(fmt::format("/proc/{}/exe", getpid()));
            }

            rocprofsys_init_tooling();
            if(_exe.empty())
            {
                rocprofsys_push_trace("main");
            }
            else
            {
                rocprofsys_push_trace(path::filename(_exe).c_str());
            }
            break;
        }
        case instrument_mode::python_profile:
        {
            rocprofsys_init_tooling();
            break;
        }
        case instrument_mode::last: break;
    }
}

bool
rocprofsys_preload()
{
    auto const _preload = get_rocprofsys_is_preloaded() && get_rocprofsys_preload() &&
                          get_env(env_vars::ENABLED, true);

    auto const _link_map = get_link_map(nullptr);
    auto const _instr_mode =
        get_env(env_vars::INSTRUMENT_MODE, dl::instrument_mode::binary_rewrite);
    for(const auto& itr : _link_map)
    {
        if(itr.find("librocprof-sys-rt.so") != std::string::npos ||
           itr.find("libdyninstAPI_RT.so") != std::string::npos)
        {
            rocprofsys_set_instrumented(static_cast<int>(_instr_mode));
            break;
        }
    }

    verify_instrumented_preloaded();

    static pid_t _once = 0;
    if(_once == getpid())
    {
        return _preload;
    }
    _once = getpid();

    if(_preload)
    {
        reset_rocprofsys_preload();
        rocprofsys_preinit_library();

#if defined(ROCPROFSYS_USE_OMPT) && ROCPROFSYS_USE_OMPT > 0
        // Resolves ompt_start_tool_f, the target of dl's exported ompt_start_tool,
        // before the OpenMP runtime searches for an OMPT tool.
        //
        // Guard against recursive_init_error (AIPROFSYST-894, regression from the
        // ROCM-25067 fix): on GPU OpenMP offloading binaries, the offload library's
        // .init_array calls omp_offloading.descriptor_reg() before this library's
        // own init runs. That triggers HSA -> rocprofiler-register -> SDK client
        // discovery -> rocprofiler_configure -> get_indirect(), which starts loading
        // librocprof-sys.so. The linker then calls our .init_array as a NEEDED
        // dependency of librocprof-sys.so -- and calling get_indirect() again here
        // would re-enter its locked C++ static-init guard and throw
        if(get_env(env_vars::USE_OMPT, false) && !g_get_indirect_in_progress)
        {
            (void) get_indirect();
        }
#endif
    }

    return _preload;
}

void
verify_instrumented_preloaded()
{
    // if preloaded then we are fine
    if(get_rocprofsys_is_preloaded())
    {
        return;
    }

    // value returned by get_instrumented is set by either:
    // - the search of the linked libraries
    // - via the instrumenter
    // if binary rewrite or runtime instrumentation, there is an opportunity for
    // LD_PRELOAD
    switch(dl::get_instrumented())
    {
        case dl::instrument_mode::none:
        case dl::instrument_mode::process_create:
        case dl::instrument_mode::python_profile:
        {
            return;
        }
        case dl::instrument_mode::binary_rewrite:
        {
            break;
        }
        case dl::instrument_mode::last:
        {
            throw std::runtime_error(
                "Invalid instrumentation type: instrument_mode::last");
        }
    }

    static const char* _notice = R"notice(

        NNNNNNNN        NNNNNNNN     OOOOOOOOO     TTTTTTTTTTTTTTTTTTTTTTTIIIIIIIIII      CCCCCCCCCCCCCEEEEEEEEEEEEEEEEEEEEEE
        N:::::::N       N::::::N   OO:::::::::OO   T:::::::::::::::::::::TI::::::::I   CCC::::::::::::CE::::::::::::::::::::E
        N::::::::N      N::::::N OO:::::::::::::OO T:::::::::::::::::::::TI::::::::I CC:::::::::::::::CE::::::::::::::::::::E
        N:::::::::N     N::::::NO:::::::OOO:::::::OT:::::TT:::::::TT:::::TII::::::IIC:::::CCCCCCCC::::CEE::::::EEEEEEEEE::::E
        N::::::::::N    N::::::NO::::::O   O::::::OTTTTTT  T:::::T  TTTTTT  I::::I C:::::C       CCCCCC  E:::::E       EEEEEE
        N:::::::::::N   N::::::NO:::::O     O:::::O        T:::::T          I::::IC:::::C                E:::::E
        N:::::::N::::N  N::::::NO:::::O     O:::::O        T:::::T          I::::IC:::::C                E::::::EEEEEEEEEE
        N::::::N N::::N N::::::NO:::::O     O:::::O        T:::::T          I::::IC:::::C                E:::::::::::::::E
        N::::::N  N::::N:::::::NO:::::O     O:::::O        T:::::T          I::::IC:::::C                E:::::::::::::::E
        N::::::N   N:::::::::::NO:::::O     O:::::O        T:::::T          I::::IC:::::C                E::::::EEEEEEEEEE
        N::::::N    N::::::::::NO:::::O     O:::::O        T:::::T          I::::IC:::::C                E:::::E
        N::::::N     N:::::::::NO::::::O   O::::::O        T:::::T          I::::I C:::::C       CCCCCC  E:::::E       EEEEEE
        N::::::N      N::::::::NO:::::::OOO:::::::O      TT:::::::TT      II::::::IIC:::::CCCCCCCC::::CEE::::::EEEEEEEE:::::E
        N::::::N       N:::::::N OO:::::::::::::OO       T:::::::::T      I::::::::I CC:::::::::::::::CE::::::::::::::::::::E
        N::::::N        N::::::N   OO:::::::::OO         T:::::::::T      I::::::::I   CCC::::::::::::CE::::::::::::::::::::E
        NNNNNNNN         NNNNNNN     OOOOOOOOO           TTTTTTTTTTT      IIIIIIIIII      CCCCCCCCCCCCCEEEEEEEEEEEEEEEEEEEEEE

                                                     _    _  _____ ______
                                                    | |  | |/ ____|  ____|
                                                    | |  | | (___ | |__
                                                    | |  | |\___ \|  __|
                                                    | |__| |____) | |____
                                                     \____/|_____/|______|

                                                         __
                         _ __ ___   ___ _ __  _ __ ___  / _|      ___ _   _ ___       _ __ _   _ _ __
                        | '__/ _ \ / __| '_ \| '__/ _ \| |_ _____/ __| | | / __|_____| '__| | | | '_ \
                        | | | (_) | (__| |_) | | | (_) |  _|_____\__ \ |_| \__ \_____| |  | |_| | | | |
                        |_|  \___/ \___| .__/|_|  \___/|_|       |___/\__, |___/     |_|   \__,_|_| |_|
                                       |_|                            |___/


    Due to a variety of edge cases we've encountered, ROCm Systems Profiller now requires that binary rewritten
    executables and libraries be launched with the 'rocprof-sys-run' executable.

    In order to launch the executable with 'rocprof-sys-run', prefix the current command with 'rocprof-sys-run'
    and a standalone double hyphen ('--').

    For MPI applications, place 'rocprof-sys-run --' after the MPI command.
    E.g.:

        <EXECUTABLE> <ARGS...>
        mpirun -n 2 <EXECUTABLE> <ARGS...>

    should be:

        rocprof-sys-run -- <EXECUTABLE> <ARGS...>
        mpirun -n 2 rocprof-sys-run -- <EXECUTABLE> <ARGS...>

    Note: the command-line arguments passed to 'rocprof-sys-run' (which are specified before the double hyphen) will override configuration variables
    and/or any configuration values specified to 'rocprof-sys-instrument' via the '--config' or '--env' options.
    E.g.:

        $ rocprof-sys-instrument -o ./sleep.inst --env ROCPROFSYS_SAMPLING_DELAY=5.0 -- sleep
        $ echo "ROCPROFSYS_SAMPLING_FREQ = 500" > rocprof-sys.cfg
        $ export ROCPROFSYS_CONFIG_FILE=rocprof-sys.cfg
        $ rocprof-sys-run --sampling-freq=100 --sampling-delay=1.0 -- ./sleep.inst 10

    In the first command, a default sampling delay of 5 seconds in embedded into the instrumented 'sleep.inst'.
    In the second command, the sampling frequency will be set to 500 interrupts per second when ROCm Systems Profiller reads the config file
    In the fourth command, the sampling frequency and sampling delay are overridden to 100 interrupts per second and 1 second, respectively, when sleep.inst runs

    Thanks for using ROCm Systems Profiler and happy optimizing!
    )notice";

    // emit notice
    std::cerr << _notice << std::endl;

    std::quick_exit(EXIT_FAILURE);
}

bool        _handle_preload = rocprofsys_preload();
main_func_t main_real       = nullptr;
init_func_t init_real       = nullptr;
}  // namespace
}  // namespace rocprofsys::dl

extern "C"
{
    void rocprofsys_main_init(void) ROCPROFSYS_INTERNAL_API;
    int  rocprofsys_main(int argc, char** argv, char** envp) ROCPROFSYS_INTERNAL_API;

    void rocprofsys_set_main_init(init_func_t) ROCPROFSYS_INTERNAL_API;
    void rocprofsys_set_main(main_func_t) ROCPROFSYS_INTERNAL_API;

    void rocprofsys_set_main_init(init_func_t _init_real)
    {
        ::rocprofsys::dl::init_real = _init_real;
    }

    void rocprofsys_set_main(main_func_t _main_real)
    {
        ::rocprofsys::dl::main_real = _main_real;
    }

    // void rocprofsys_main_init(int argc, char** argv, char** envp)
    // {
    //     ROCPROFSYS_DL_LOG(0, "%s\n", __FUNCTION__);
    //     using ::rocprofsys::common::get_env;
    //     using ::rocprofsys::dl::get_default_mode;

    //     // prevent re-entry
    //     static int _reentry = 0;
    //     if(_reentry > 0) return -1;
    //     _reentry = 1;

    //     int ret = 0;

    //     if(::rocprofsys::dl::init_real)
    //     {
    //         if(envp)
    //         {
    //             size_t _idx = 0;
    //             while(envp[_idx] != nullptr)
    //             {
    //                 auto _env_v = std::string_view{ envp[_idx++] };
    //                 if(_env_v.find("ROCPROFSYS") != 0 &&
    //                    _env_v.find("librocprof-sys") == std::string_view::npos)
    //                     continue;
    //                 auto _pos = _env_v.find('=');
    //                 if(_pos < _env_v.length())
    //                 {
    //                     auto _var = std::string{ _env_v }.substr(0, _pos);
    //                     auto _val = std::string{ _env_v }.substr(_pos + 1);
    //                     ROCPROFSYS_DL_LOG(1, "%s(%s, %s)\n", "rocprofsys_set_env",
    //                                       _var.c_str(), _val.c_str());
    //                     setenv(_var.c_str(), _val.c_str(), 0);
    //                 }
    //             }
    //         }

    //         ret = (*::rocprofsys::dl::init_real)(argc, argv, envp);
    //     }
    //     else
    //     {
    //         ROCPROFSYS_DL_LOG(
    //             0, "%s\n",
    //             "Unsuccessful wrapping of init: nullptr to real init function");
    //     }

    //     auto _mode = get_env("ROCPROFSYS_MODE", get_default_mode());
    //     rocprofsys_init(_mode.c_str(),
    //                     dl::get_instrumented() == dl::instrument_mode::binary_rewrite,
    //                     argv[0]);

    //     return ret;
    // }

    // int rocprofsys_main(int argc, char** argv, char** envp)
    // {
    //     ROCPROFSYS_DL_LOG(0, "%s\n", __FUNCTION__);

    //     // prevent re-entry
    //     static int _reentry = 0;
    //     if(_reentry > 0) return -1;
    //     _reentry = 1;

    //     if(!::rocprofsys::dl::main_real)
    //         throw std::runtime_error("[rocprof-sys][dl] Unsuccessful wrapping of main:
    //         "
    //                                  "nullptr to real main function");

    //     rocprofsys_push_trace(basename(argv[0]));

    //     int ret = (*::rocprofsys::dl::main_real)(argc, argv, envp);

    //     rocprofsys_pop_trace(basename(argv[0]));
    //     rocprofsys_finalize();

    //     return ret;
    // }

    void rocprofsys_main_init(void)
    {
        ROCPROFSYS_DL_LOG(0, "[%s].\n", __FUNCTION__);

        if(::rocprofsys::dl::init_real)
        {
            // Call real init function
            (*::rocprofsys::dl::init_real)();
        }
        else
        {
            ROCPROFSYS_DL_LOG(
                0, "Unsuccessful wrapping of init: real_init function is nullptr.\n");
        }
    }

    int rocprofsys_main(int argc, char** argv, char** envp)
    {
        ROCPROFSYS_DL_LOG(0, "%s\n", __FUNCTION__);
        using ::rocprofsys::common::get_env;
        using ::rocprofsys::dl::get_default_mode;

        // prevent re-entry
        static int _reentry = 0;
        if(_reentry > 0)
        {
            return -1;
        }
        _reentry = 1;

        if(!::rocprofsys::dl::main_real)
        {
            throw std::runtime_error("[rocprof-sys][dl] Unsuccessful wrapping of main: "
                                     "real_main function is nullptr.");
        }

        if(envp)
        {
            size_t _idx = 0;
            while(envp[_idx] != nullptr)
            {
                auto const _env_v = std::string_view{ envp[_idx++] };
                if(!_env_v.starts_with("ROCPROFSYS") &&
                   _env_v.find("librocprof-sys") == std::string_view::npos)
                {
                    continue;
                }
                if(auto const parsed =
                       rocprofsys::utility::string::split_key_value(_env_v))
                {
                    auto const key   = std::string{ parsed->key };
                    auto const value = std::string{ parsed->value };
                    ROCPROFSYS_DL_LOG(1, "%s(%s, %s)\n", "rocprofsys_set_env",
                                      key.c_str(), value.c_str());
                    setenv(key.c_str(), value.c_str(), 0);
                }
            }
        }

        auto const _mode = get_env(rocprofsys::env_vars::MODE, get_default_mode());
        rocprofsys_init(_mode.c_str(),
                        dl::get_instrumented() == dl::instrument_mode::binary_rewrite,
                        argv[0]);

        const int ret = (*::rocprofsys::dl::main_real)(argc, argv, envp);

        rocprofsys_pop_trace(rocprofsys::path::filename(argv[0]).c_str());
        rocprofsys_finalize();

        return ret;
    }
}  // extern "C"
