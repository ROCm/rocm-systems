// Copyright (c) 2023-2026 Advanced Micro Devices, Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#define GNU_SOURCE 1

#include <rocprofiler-register/rocprofiler-register.h>

#include "details/checked_lock.hpp"
#include "details/dl.hpp"
#include "details/environment.hpp"
#include "details/filesystem.hpp"
#include "details/library_config.hpp"
#include "details/logging.hpp"
#include "details/scope_destructor.hpp"
#include "details/utility.hpp"

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <glog/logging.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <optional>
#include <regex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <dlfcn.h>
#include <unistd.h>

namespace
{
using rocprofiler_register_library_api_table_func_t =
    decltype(::rocprofiler_register_library_api_table)*;
}

extern "C" {
#pragma weak rocprofiler_configure
#pragma weak rocprofiler_set_api_table
#pragma weak rocprofiler_attach
#pragma weak rocprofiler_detach
#pragma weak rocprofiler_attach_set_api_table
#pragma weak rocprofiler_register_import_hip
#pragma weak rocprofiler_register_import_hip_static
#pragma weak rocprofiler_register_import_hip_compiler
#pragma weak rocprofiler_register_import_hip_compiler_static
#pragma weak rocprofiler_register_import_hsa
#pragma weak rocprofiler_register_import_hsa_static
#pragma weak rocprofiler_register_import_roctx
#pragma weak rocprofiler_register_import_roctx_static

typedef struct rocprofiler_client_id_t
{
    const char*    name;    ///< clients should set this value for debugging
    const uint32_t handle;  ///< internal handle
} rocprofiler_client_id_t;

typedef void (*rocprofiler_client_finalize_t)(rocprofiler_client_id_t);

typedef int (*rocprofiler_tool_initialize_t)(rocprofiler_client_finalize_t finalize_func,
                                             void*                         tool_data);

typedef void (*rocprofiler_tool_finalize_t)(void* tool_data);

typedef struct rocprofiler_tool_configure_result_t
{
    size_t                        size;        ///< in case of future extensions
    rocprofiler_tool_initialize_t initialize;  ///< context creation
    rocprofiler_tool_finalize_t   finalize;    ///< cleanup
    void* tool_data;  ///< data to provide to init and fini callbacks
} rocprofiler_tool_configure_result_t;

extern rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t, const char*, uint32_t, rocprofiler_client_id_t*);

extern int
rocprofiler_set_api_table(const char*, uint64_t, uint64_t, void**, uint64_t);

extern int
rocprofiler_internal_configure_attachment_tools_v1(const char*);

extern int
rocprofiler_attach(void);

extern int
rocprofiler_detach(void);

extern int
rocprofiler_attach_set_api_table(const char*,
                                 uint64_t,
                                 uint64_t,
                                 void**,
                                 uint64_t,
                                 rocprofiler_register_library_api_table_func_t);

extern uint32_t
rocprofiler_register_import_hip(void);

extern uint32_t
rocprofiler_register_import_hip_compiler(void);

extern uint32_t
rocprofiler_register_import_hsa(void);

extern uint32_t
rocprofiler_register_import_roctx(void);

extern uint32_t
rocprofiler_register_import_hip_static(void);

extern uint32_t
rocprofiler_register_import_hip_compiler_static(void);

extern uint32_t
rocprofiler_register_import_hsa_static(void);

extern uint32_t
rocprofiler_register_import_roctx_static(void);
}

namespace
{
using namespace rocprofiler_register;
using rocprofiler_set_api_table_t = decltype(::rocprofiler_set_api_table)*;
using rocprofiler_configure_attachment_tools_t =
    decltype(::rocprofiler_internal_configure_attachment_tools_v1)*;
using rocprofiler_attach_set_api_table_t = decltype(::rocprofiler_attach_set_api_table)*;
using rocprofiler_attach_func_t          = decltype(::rocprofiler_attach)*;
using rocprofiler_detach_func_t          = decltype(::rocprofiler_detach)*;
using rocp_set_api_table_data_t          = std::tuple<void*,
                                             rocprofiler_set_api_table_t,
                                             rocprofiler_attach_func_t,
                                             rocprofiler_detach_func_t>;

using bitset_t = std::bitset<sizeof(rocprofiler_register_library_indentifier_t::handle)>;

static_assert(sizeof(bitset_t) ==
                  sizeof(rocprofiler_register_library_indentifier_t::handle),
              "bitset should be same at uint64_t");

constexpr auto shared_library_prefix =
    std::string_view{ ROCPROFILER_REGISTER_SHARED_LIBRARY_PREFIX };
constexpr auto shared_library_suffix =
    std::string_view{ ROCPROFILER_REGISTER_SHARED_LIBRARY_SUFFIX };

std::string
get_unversioned_library_name(std::string_view base_name)
{
    return fmt::format("{}{}{}", shared_library_prefix, base_name, shared_library_suffix);
}

std::string
get_versioned_library_name(std::string_view base_name, std::string_view soversion)
{
#if defined(_WIN32)
    static_cast<void>(soversion);
    return get_unversioned_library_name(base_name);
#elif defined(__APPLE__)
    return fmt::format(
        "{}{}.{}{}", shared_library_prefix, base_name, soversion, shared_library_suffix);
#else
    return fmt::format(
        "{}{}{}.{}", shared_library_prefix, base_name, shared_library_suffix, soversion);
#endif
}

std::string
get_versioned_library_name(std::string_view base_name, uint32_t soversion)
{
    return get_versioned_library_name(base_name, std::to_string(soversion));
}

enum class load_library_kind : uint8_t
{
    sdk,
    attach,
};

template <load_library_kind>
struct load_library_trait;

#define ROCPROFILER_REGISTER_DEFINE_LOAD_LIBRARY_TRAIT(                                   \
    KIND, BASE_NAME, MIN_SOVERSION, MAX_SOVERSION, ENTRYPOINT)                            \
    template <>                                                                           \
    struct load_library_trait<load_library_kind::KIND>                                    \
    {                                                                                     \
        static constexpr auto        base_name           = std::string_view{ BASE_NAME }; \
        static constexpr uint32_t    min_soversion       = MIN_SOVERSION;                 \
        static constexpr uint32_t    max_soversion       = MAX_SOVERSION;                 \
        static constexpr const char* required_entrypoint = ENTRYPOINT;                    \
                                                                                          \
        static_assert(min_soversion <= max_soversion);                                    \
    }

// These ranges enumerate known-compatible SONAME fallbacks. Libraries found through
// weak symbols, RTLD_DEFAULT, or the unversioned name retain the existing symbol-based
// compatibility behavior.
// rocprofiler_set_api_table has the same signature in SDK SOVERSIONs 0 and 1.
ROCPROFILER_REGISTER_DEFINE_LOAD_LIBRARY_TRAIT(sdk,
                                               "rocprofiler-sdk",
                                               0,
                                               1,
                                               "rocprofiler_set_api_table");
// The attachment helper and its registration entry point were introduced in ABI 1.
ROCPROFILER_REGISTER_DEFINE_LOAD_LIBRARY_TRAIT(attach,
                                               "rocprofiler-sdk-attach",
                                               1,
                                               1,
                                               "rocprofiler_attach_set_api_table");

#undef ROCPROFILER_REGISTER_DEFINE_LOAD_LIBRARY_TRAIT

using rocprofiler_sdk_load_trait    = load_library_trait<load_library_kind::sdk>;
using rocprofiler_attach_load_trait = load_library_trait<load_library_kind::attach>;

template <typename TraitT>
std::vector<std::string>
get_default_library_candidates()
{
    auto candidates    = std::vector<std::string>{};
    auto append_unique = [&candidates](std::string name) {
        if(std::find(candidates.begin(), candidates.end(), name) == candidates.end())
            candidates.emplace_back(std::move(name));
    };

    // Preserve the existing unversioned lookup, then support runtime-only installations
    // which provide only known-compatible SONAMEs.
    append_unique(get_unversioned_library_name(TraitT::base_name));
    for(auto soversion = TraitT::max_soversion;; --soversion)
    {
        append_unique(get_versioned_library_name(TraitT::base_name, soversion));
        if(soversion == TraitT::min_soversion) break;
    }

    return candidates;
}

constexpr auto rocprofiler_lib_register_entrypoint =
    rocprofiler_sdk_load_trait::required_entrypoint;
constexpr auto rocprofiler_attach_lib_register_entrypoint =
    rocprofiler_attach_load_trait::required_entrypoint;
constexpr auto rocprofiler_lib_attach_entrypoint = "rocprofiler_attach";
constexpr auto rocprofiler_lib_detach_entrypoint = "rocprofiler_detach";

const auto rocprofiler_register_lib_name =
    get_versioned_library_name("rocprofiler-register", ROCPROFILER_REGISTER_SOVERSION);

enum rocp_reg_supported_library  // NOLINT(performance-enum-size)
{
    ROCP_REG_HSA = 0,
    ROCP_REG_HIP,
    ROCP_REG_ROCTX,
    ROCP_REG_HIP_COMPILER,
    ROCP_REG_RCCL,
    ROCP_REG_ROCDECODE,
    ROCP_REG_ROCJPEG,
    ROCP_REG_ROCATTACH,
    ROCP_REG_HIPFILE,
    ROCP_REG_ROCSHMEM,
    ROCP_REG_LAST,
};

template <size_t>
struct supported_library_trait
{
    static constexpr bool              specialized  = false;
    static constexpr auto              value        = ROCP_REG_LAST;
    static constexpr const char* const common_name  = nullptr;
    static constexpr const char* const symbol_name  = nullptr;
    static constexpr const char* const library_name = nullptr;
};

template <size_t Idx>
struct rocp_reg_error_message;

#define ROCP_REG_DEFINE_LIBRARY_TRAITS(ENUM, NAME, SYM_NAME, LIB_NAME)                   \
    template <>                                                                          \
    struct supported_library_trait<ENUM>                                                 \
    {                                                                                    \
        static constexpr bool specialized  = true;                                       \
        static constexpr auto value        = ENUM;                                       \
        static constexpr auto common_name  = NAME;                                       \
        static constexpr auto symbol_name  = SYM_NAME;                                   \
        static constexpr auto library_name = LIB_NAME;                                   \
    };

#define ROCP_REG_DEFINE_ERROR_MESSAGE(ENUM, MSG)                                         \
    template <>                                                                          \
    struct rocp_reg_error_message<ENUM>                                                  \
    {                                                                                    \
        static constexpr auto value = MSG;                                               \
    };

ROCP_REG_DEFINE_LIBRARY_TRAITS(ROCP_REG_HSA,
                               "hsa",
                               "rocprofiler_register_import_hsa",
                               "libhsa-runtime64.so.[2-9]($|\\.[0-9\\.]+)")

ROCP_REG_DEFINE_LIBRARY_TRAITS(ROCP_REG_HIP,
                               "hip",
                               "rocprofiler_register_import_hip",
                               "libamdhip64.so.[6-9]($|\\.[0-9\\.]+)")

ROCP_REG_DEFINE_LIBRARY_TRAITS(ROCP_REG_ROCTX,
                               "roctx",
                               "rocprofiler_register_import_roctx",
                               "libroctx64.so.[4-9]($|\\.[0-9\\.]+)")

ROCP_REG_DEFINE_LIBRARY_TRAITS(ROCP_REG_HIP_COMPILER,
                               "hip_compiler",
                               "rocprofiler_register_import_hip_compiler",
                               "libamdhip64.so.[6-9]($|\\.[0-9\\.]+)")

ROCP_REG_DEFINE_LIBRARY_TRAITS(ROCP_REG_RCCL,
                               "rccl",
                               "rocprofiler_register_import_rccl",
                               "librccl.so.[6-9]($|\\.[0-9\\.]+)")

ROCP_REG_DEFINE_LIBRARY_TRAITS(ROCP_REG_ROCDECODE,
                               "rocdecode",
                               "rocprofiler_register_import_rocdecode",
                               "librocdecode.so.[0-9]($|\\.[0-9\\.]+)")

ROCP_REG_DEFINE_LIBRARY_TRAITS(ROCP_REG_ROCJPEG,
                               "rocjpeg",
                               "rocprofiler_register_import_rocjpeg",
                               "librocjpeg.so.[0-9]($|\\.[0-9\\.]+)")

ROCP_REG_DEFINE_LIBRARY_TRAITS(ROCP_REG_ROCSHMEM,
                               "rocshmem",
                               "rocprofiler_register_import_rocshmem",
                               "librocshmem.so.[0-9]($|\\.[0-9\\.]+)")

ROCP_REG_DEFINE_LIBRARY_TRAITS(ROCP_REG_ROCATTACH,
                               "rocattach",
                               "rocprofiler_register_import_attach",
                               "librocprofiler-sdk-attach.so.[0-9]($|\\.[0-9\\.]+)")

ROCP_REG_DEFINE_LIBRARY_TRAITS(ROCP_REG_HIPFILE,
                               "hipFile",
                               "rocprofiler_register_import_hipFile",
                               "libhipfile.so.[0-9]($|\\.[0-9\\.]+)")

ROCP_REG_DEFINE_ERROR_MESSAGE(ROCP_REG_SUCCESS, "Success")
ROCP_REG_DEFINE_ERROR_MESSAGE(ROCP_REG_NO_TOOLS, "rocprofiler-register found no tools")
ROCP_REG_DEFINE_ERROR_MESSAGE(ROCP_REG_DEADLOCK, "rocprofiler-register deadlocked")
ROCP_REG_DEFINE_ERROR_MESSAGE(ROCP_REG_BAD_API_TABLE_LENGTH,
                              "Library passed an invalid number of API tables")
ROCP_REG_DEFINE_ERROR_MESSAGE(ROCP_REG_UNSUPPORTED_API, "Library's API is not supported")
ROCP_REG_DEFINE_ERROR_MESSAGE(ROCP_REG_INVALID_API_ADDRESS,
                              "Invalid API address (secure mode enabled)")
ROCP_REG_DEFINE_ERROR_MESSAGE(ROCP_REG_ROCPROFILER_ERROR,
                              "Unspecified rocprofiler-register error")
ROCP_REG_DEFINE_ERROR_MESSAGE(
    ROCP_REG_EXCESS_API_INSTANCES,
    "Too many instances of the same library API were registered")
ROCP_REG_DEFINE_ERROR_MESSAGE(
    ROCP_REG_INVALID_ARGUMENT,
    "rocprofiler-register API function was provided an invalid argument")
ROCP_REG_DEFINE_ERROR_MESSAGE(
    ROCP_REG_ATTACHMENT_NOT_AVAILABLE,
    "Attachment support is unavailable or has not been initialized.")
ROCP_REG_DEFINE_ERROR_MESSAGE(ROCP_REG_ATTACH_CONFIG_MISMATCH,
                              "Reattach cannot change the collection configuration")
ROCP_REG_DEFINE_ERROR_MESSAGE(ROCP_REG_ATTACH_KERNEL_INCLUDE_MISMATCH,
                              "Reattach cannot change --kernel-include-regex")
ROCP_REG_DEFINE_ERROR_MESSAGE(ROCP_REG_ATTACH_KERNEL_EXCLUDE_MISMATCH,
                              "Reattach cannot change --kernel-exclude-regex")
ROCP_REG_DEFINE_ERROR_MESSAGE(ROCP_REG_ATTACH_KERNEL_RANGE_MISMATCH,
                              "Reattach cannot change --kernel-iteration-range")

auto
get_this_library_path()
{
    auto _this_lib_path = binary::get_linked_path(rocprofiler_register_lib_name,
                                                  { RTLD_NOLOAD | RTLD_LAZY });
    LOG_IF(FATAL, !_this_lib_path)
        << rocprofiler_register_lib_name
        << " could not locate itself in the list of loaded libraries";
    return fs::path{ *_this_lib_path }.parent_path().string();
}

template <size_t Idx, size_t... Tail>
constexpr auto
rocprofiler_register_error_string(rocprofiler_register_error_code_t _ec,
                                  std::index_sequence<Idx, Tail...>)
{
    if(_ec == Idx) return rocp_reg_error_message<Idx>::value;

    if constexpr(sizeof...(Tail) > 0)
    {
        return rocprofiler_register_error_string(_ec, std::index_sequence<Tail...>{});
    }
    else
    {
        return "rocprofiler_register_unknown_error";
    }
}

struct rocp_import
{
    rocp_reg_supported_library library_idx  = ROCP_REG_LAST;
    std::string_view           common_name  = {};
    std::string_view           symbol_name  = {};
    std::string_view           library_name = {};
};

template <size_t... Idx>
auto rocp_reg_get_imports(std::index_sequence<Idx...>)
{
    auto _data        = std::vector<rocp_import>{};
    auto _import_scan = [&_data](auto _info) {
        if(_info.specialized)
        {
            _data.emplace_back(rocp_import{
                _info.value, _info.common_name, _info.symbol_name, _info.library_name });
        }
    };

    (_import_scan(supported_library_trait<Idx>{}), ...);
    return _data;
}

struct loaded_library
{
    void* handle     = nullptr;
    void* entrypoint = nullptr;
};

struct opened_library
{
    void*       handle = nullptr;
    std::string path   = {};
};

opened_library open_library_local(std::string_view);

loaded_library
load_library(const std::vector<std::string>&,
             const char*,
             const std::vector<std::string>& = {});

// directory of the attach library loaded at HSA registration (empty if none)
auto attach_library_directory = std::string{};

rocp_set_api_table_data_t
rocp_load_rocprofiler_lib(const std::string& _rocp_reg_lib);

struct rocp_scan_data
{
    void*                       handle           = nullptr;
    rocprofiler_set_api_table_t set_api_table_fn = nullptr;
    rocprofiler_attach_func_t   attach_fn        = nullptr;
    rocprofiler_detach_func_t   detach_fn        = nullptr;
};

auto existing_scanned_data = rocp_scan_data{};

rocp_scan_data
rocp_reg_scan_for_tools()
{
    auto* _configure_func = dlsym(RTLD_DEFAULT, "rocprofiler_configure");
    auto  _rocp_tool_libs = common::get_env("ROCP_TOOL_LIBRARIES", std::string{});
    auto  _rocp_reg_lib = common::get_env("ROCPROFILER_REGISTER_LIBRARY", std::string{});
    bool  _force_tool =
        common::get_env("ROCPROFILER_REGISTER_FORCE_LOAD",
                        !_rocp_reg_lib.empty() || !_rocp_tool_libs.empty());

    bool _found_tool =
        (rocprofiler_configure != nullptr || _configure_func != nullptr || _force_tool);

    static void*                       rocprofiler_lib_handle    = nullptr;
    static rocprofiler_set_api_table_t rocprofiler_lib_config_fn = nullptr;
    static rocprofiler_attach_func_t   rocprofiler_lib_attach_fn = nullptr;
    static rocprofiler_detach_func_t   rocprofiler_lib_detach_fn = nullptr;

    if(_found_tool)
    {
        if(rocprofiler_lib_handle && rocprofiler_lib_config_fn)
            return rocp_scan_data{ rocprofiler_lib_handle,
                                   rocprofiler_lib_config_fn,
                                   rocprofiler_lib_attach_fn,
                                   rocprofiler_lib_detach_fn };

        std::tie(rocprofiler_lib_handle,
                 rocprofiler_lib_config_fn,
                 rocprofiler_lib_attach_fn,
                 rocprofiler_lib_detach_fn) = rocp_load_rocprofiler_lib(_rocp_reg_lib);

        LOG_IF(FATAL, !rocprofiler_lib_config_fn)
            << rocprofiler_lib_register_entrypoint << " not found after trying "
            << ((_rocp_reg_lib.empty()) ? "the default rocprofiler-sdk library candidates"
                                        : _rocp_reg_lib);
    }
    else if(_found_tool && rocprofiler_set_api_table)
    {
        rocprofiler_lib_config_fn = &rocprofiler_set_api_table;
        rocprofiler_lib_attach_fn = &rocprofiler_attach;
        rocprofiler_lib_detach_fn = &rocprofiler_detach;
    }

    return rocp_scan_data{ rocprofiler_lib_handle,
                           rocprofiler_lib_config_fn,
                           rocprofiler_lib_attach_fn,
                           rocprofiler_lib_detach_fn };
}

opened_library
open_library_local(std::string_view _rocp_reg_lib)
{
    void* rocprofiler_lib_handle = nullptr;

    if(_rocp_reg_lib.empty()) return {};

    auto _rocp_reg_lib_path        = fs::path{ _rocp_reg_lib };
    auto _rocp_reg_lib_is_absolute = _rocp_reg_lib_path.is_absolute();

    // check to see if the rocprofiler library is already loaded
    rocprofiler_lib_handle =
        dlopen(_rocp_reg_lib_path.c_str(), RTLD_NOLOAD | RTLD_LOCAL | RTLD_LAZY);

    if(rocprofiler_lib_handle)
    {
        LOG(INFO) << "found loaded " << _rocp_reg_lib << " library at "
                  << _rocp_reg_lib_path.string() << " (handle=" << rocprofiler_lib_handle
                  << ") via RTLD_NOLOAD | RTLD_LOCAL | RTLD_LAZY";
    }

    // Probe with local visibility so a candidate is not globally exposed before its
    // required entry point is validated.
    if(!rocprofiler_lib_handle)
    {
        rocprofiler_lib_handle =
            dlopen(_rocp_reg_lib_path.c_str(), RTLD_LOCAL | RTLD_LAZY);

        if(rocprofiler_lib_handle)
        {
            LOG(INFO) << "opened " << _rocp_reg_lib << " library at "
                      << _rocp_reg_lib_path.string()
                      << " (handle=" << rocprofiler_lib_handle
                      << ") via RTLD_LOCAL | RTLD_LAZY";
        }
    }

    // Try the same relative path from the rocprofiler-register installation.
    if(!rocprofiler_lib_handle && !_rocp_reg_lib_is_absolute)
    {
        _rocp_reg_lib_path = fs::path{ get_this_library_path() } / _rocp_reg_lib_path;
        rocprofiler_lib_handle =
            dlopen(_rocp_reg_lib_path.c_str(), RTLD_LOCAL | RTLD_LAZY);
    }

    LOG_IF(INFO, rocprofiler_lib_handle != nullptr)
        << "locally opened " << _rocp_reg_lib << " library at "
        << _rocp_reg_lib_path.string() << " (handle=" << rocprofiler_lib_handle << ")";

    return opened_library{ rocprofiler_lib_handle, _rocp_reg_lib_path.string() };
}

std::string
format_library_candidates(const std::vector<std::string>& candidates)
{
    return fmt::format("{}", fmt::join(candidates.begin(), candidates.end(), ", "));
}

template <typename TraitT>
bool
has_library_candidate(const fs::path& directory)
{
    for(const auto& candidate : get_default_library_candidates<TraitT>())
    {
        auto ec = std::error_code{};
        if(fs::exists(directory / candidate, ec) && !ec) return true;
    }
    return false;
}

std::string
get_library_directory(void* symbol)
{
    auto info = Dl_info{};
    if(symbol == nullptr || dladdr(symbol, &info) == 0 || info.dli_fname == nullptr)
        return std::string{};
    return fs::path{ info.dli_fname }.parent_path().string();
}

// Ordered directories to search for the attach library. The attach library must match
// the rocprofiler-sdk core it will be paired with, so prefer directories which contain
// (or already provided) that core over rocprofiler-register's own directory.
std::vector<std::string>
get_attach_library_anchors()
{
    auto anchors       = std::vector<std::string>{};
    auto append_unique = [&anchors](std::string directory) {
        if(!directory.empty() &&
           std::find(anchors.begin(), anchors.end(), directory) == anchors.end())
            anchors.emplace_back(std::move(directory));
    };

    // 1. a rocprofiler-sdk core that is already loaded in the process
    append_unique(
        get_library_directory(dlsym(RTLD_DEFAULT, rocprofiler_lib_register_entrypoint)));

    // 2. LD_LIBRARY_PATH directories which provide both an attach and an SDK core library
    for(const auto& itr :
        utility::delimit(common::get_env("LD_LIBRARY_PATH", std::string{}), ":"))
    {
        auto directory = fs::path{ itr };
        if(has_library_candidate<rocprofiler_attach_load_trait>(directory) &&
           has_library_candidate<rocprofiler_sdk_load_trait>(directory))
            append_unique(directory.string());
    }

    // 3. this installation, for layouts without LD_LIBRARY_PATH configured
    append_unique(get_this_library_path());

    return anchors;
}

loaded_library
load_library(const std::vector<std::string>& candidates,
             const char*                     required_entrypoint,
             const std::vector<std::string>& anchor_directories)
{
    auto search_candidates = std::vector<std::string>{};
    auto append_unique     = [&search_candidates](std::string candidate) {
        if(std::find(search_candidates.begin(), search_candidates.end(), candidate) ==
           search_candidates.end())
            search_candidates.emplace_back(std::move(candidate));
    };

    // Try every candidate from each anchor directory before searching globally.
    // Otherwise a missing local unversioned name could select an unrelated system
    // installation before reaching an anchored SONAME.
    for(const auto& anchor : anchor_directories)
    {
        auto library_directory = fs::path{ anchor };
        for(const auto& candidate : candidates)
        {
            auto path = fs::path{ candidate };
            if(path.is_absolute()) continue;

            auto colocated = library_directory / path;
            auto ec        = std::error_code{};
            if(fs::exists(colocated, ec) && !ec) append_unique(colocated.string());
        }
    }

    for(const auto& candidate : candidates)
        append_unique(candidate);

    for(const auto& candidate : search_candidates)
    {
        auto opened = open_library_local(candidate);
        if(!opened.handle) continue;

        dlerror();
        auto* entrypoint = dlsym(opened.handle, required_entrypoint);
        auto* error      = dlerror();
        if(error == nullptr && entrypoint != nullptr)
        {
            auto* handle =
                dlopen(opened.path.c_str(), RTLD_NOLOAD | RTLD_GLOBAL | RTLD_LAZY);
            if(!handle) handle = dlopen(opened.path.c_str(), RTLD_GLOBAL | RTLD_LAZY);

            void*       promoted_entrypoint = nullptr;
            const char* promotion_error     = nullptr;
            if(handle)
            {
                dlerror();
                promoted_entrypoint = dlsym(handle, required_entrypoint);
                promotion_error     = dlerror();
            }

            dlclose(opened.handle);
            if(!handle || promotion_error != nullptr || promoted_entrypoint == nullptr)
            {
                if(handle) dlclose(handle);
                continue;
            }

            LOG(INFO) << "selected " << candidate << " for entry point "
                      << required_entrypoint;
            return loaded_library{ handle, promoted_entrypoint };
        }

        dlclose(opened.handle);
    }

    LOG(WARNING) << "failed to load a library containing '" << required_entrypoint
                 << "'. Tried: " << format_library_candidates(search_candidates);
    return {};
}

rocp_set_api_table_data_t
rocp_load_rocprofiler_lib(const std::string& _rocp_reg_lib)
{
    void*                       rocprofiler_lib_handle    = nullptr;
    rocprofiler_set_api_table_t rocprofiler_lib_config_fn = nullptr;
    rocprofiler_attach_func_t   rocprofiler_lib_attach_fn = nullptr;
    rocprofiler_detach_func_t   rocprofiler_lib_detach_fn = nullptr;

    if(rocprofiler_set_api_table)
    {
        rocprofiler_lib_config_fn = &rocprofiler_set_api_table;
        rocprofiler_lib_attach_fn = &rocprofiler_attach;
        rocprofiler_lib_detach_fn = &rocprofiler_detach;
    }

    // return if found via LD_PRELOAD
    if(rocprofiler_lib_config_fn)
        return std::make_tuple(rocprofiler_lib_handle,
                               rocprofiler_lib_config_fn,
                               rocprofiler_lib_attach_fn,
                               rocprofiler_lib_detach_fn);

    // look to see if entrypoint function is already a symbol
    *(void**) (&rocprofiler_lib_config_fn) =
        dlsym(RTLD_DEFAULT, rocprofiler_lib_register_entrypoint);
    *(void**) (&rocprofiler_lib_attach_fn) =
        dlsym(RTLD_DEFAULT, rocprofiler_lib_attach_entrypoint);
    *(void**) (&rocprofiler_lib_detach_fn) =
        dlsym(RTLD_DEFAULT, rocprofiler_lib_detach_entrypoint);

    // return if found via RTLD_DEFAULT
    if(rocprofiler_lib_config_fn)
    {
        return std::make_tuple(rocprofiler_lib_handle,
                               rocprofiler_lib_config_fn,
                               rocprofiler_lib_attach_fn,
                               rocprofiler_lib_detach_fn);
    }

    auto use_default_candidates = _rocp_reg_lib.empty();
    auto candidates             = (use_default_candidates)
                                      ? get_default_library_candidates<rocprofiler_sdk_load_trait>()
                                      : std::vector<std::string>{ _rocp_reg_lib };
    auto anchors                = std::vector<std::string>{};
    if(use_default_candidates)
    {
        // the core must match an already loaded attach library
        if(!attach_library_directory.empty())
            anchors.emplace_back(attach_library_directory);
        anchors.emplace_back(get_this_library_path());
    }
    auto loaded = load_library(candidates, rocprofiler_lib_register_entrypoint, anchors);
    rocprofiler_lib_handle                 = loaded.handle;
    *(void**) (&rocprofiler_lib_config_fn) = loaded.entrypoint;

    if(!rocprofiler_lib_handle)
        return std::make_tuple(rocprofiler_lib_handle,
                               rocprofiler_lib_config_fn,
                               rocprofiler_lib_attach_fn,
                               rocprofiler_lib_detach_fn);

    *(void**) (&rocprofiler_lib_attach_fn) =
        dlsym(rocprofiler_lib_handle, rocprofiler_lib_attach_entrypoint);

    *(void**) (&rocprofiler_lib_detach_fn) =
        dlsym(rocprofiler_lib_handle, rocprofiler_lib_detach_entrypoint);

    LOG_IF(INFO, rocprofiler_lib_config_fn != nullptr)
        << "Found " << rocprofiler_lib_register_entrypoint << " symbol";

    LOG_IF(INFO, rocprofiler_lib_attach_fn != nullptr)
        << "Found " << rocprofiler_lib_attach_entrypoint << " symbol";

    LOG_IF(INFO, rocprofiler_lib_detach_fn != nullptr)
        << "Found " << rocprofiler_lib_detach_entrypoint << " symbol";

    return std::make_tuple(rocprofiler_lib_handle,
                           rocprofiler_lib_config_fn,
                           rocprofiler_lib_attach_fn,
                           rocprofiler_lib_detach_fn);
}

struct registered_library_api_table
{
    bool                               propagated     = false;
    const char*                        common_name    = nullptr;
    rocprofiler_register_import_func_t import_func    = nullptr;
    uint32_t                           lib_version    = 0;
    std::vector<void*>                 api_tables     = {};
    uint64_t                           instance_value = 0;
};

constexpr auto instance_bits     = sizeof(uint64_t) * 8;  // bits in instance_counters
constexpr auto max_instances     = instance_bits * ROCP_REG_LAST;
constexpr auto library_seq       = std::make_index_sequence<ROCP_REG_LAST>{};
auto           import_info       = rocp_reg_get_imports(library_seq);
auto           instance_counters = std::array<std::atomic_uint64_t, ROCP_REG_LAST>{};
auto           registered =
    std::array<std::optional<registered_library_api_table>, max_instances>{};
// Serialises concurrent callers and detects (disallowed) recursive re-entry.
auto registration_mutex = common::checked_mutex{};

std::optional<registered_library_api_table>*
rocp_add_registered_library_api_table(const char*                        common_name,
                                      rocprofiler_register_import_func_t import_func,
                                      uint32_t                           lib_version,
                                      void**                             api_tables,
                                      uint64_t                           api_tables_len,
                                      uint64_t                           instance_val)
{
    LOG(INFO) << fmt::format("rocprofiler-register library api table registration:\n\t-"
                             "name: {}\n\t- version: {}\n\t- # tables: {}",
                             common_name,
                             lib_version,
                             api_tables_len);

    constexpr auto rocattach_name =
        supported_library_trait<ROCP_REG_ROCATTACH>::common_name;
    const bool is_rocattach = (std::string_view{ common_name } == rocattach_name);

    auto _tables = std::vector<void*>{};
    _tables.reserve(api_tables_len);
    for(uint64_t i = 0; i < api_tables_len; ++i)
        _tables.emplace_back(api_tables[i]);

    auto _entry =
        registered_library_api_table{ false,       common_name,        import_func,
                                      lib_version, std::move(_tables), instance_val };

    if(is_rocattach)
    {
        // Insert rocattach at index 0 so that rocp_invoke_registrations always propagates
        // it before any other API table. Shift existing entries right to make room.
        auto* end = registered.begin();
        while(end != registered.end() && *end)
            ++end;
        if(end == registered.end()) return nullptr;
        for(auto* itr = end; itr != registered.begin(); --itr)
            *itr = std::move(*(itr - 1));
        registered[0] = std::move(_entry);
        return registered.data();
    }

    for(auto& itr : registered)
    {
        if(!itr)
        {
            itr = std::move(_entry);
            return &itr;
        }
    }

    return nullptr;
}

rocprofiler_register_error_code_t
rocp_invoke_registrations(bool invoke_all)
{
    auto _lk = common::checked_lock{ registration_mutex };
    if(_lk.recursive) return ROCP_REG_DEADLOCK;

    for(auto& itr : registered)
    {
        if(itr)
        {
            const auto is_rocattach =
                std::string_view{ itr->common_name } ==
                supported_library_trait<ROCP_REG_ROCATTACH>::common_name;
            // Runtime tables are replayed for new clients; rocattach is process-lifetime
            // state, and replaying it would duplicate helper subscriptions and
            // existing-queue events.
            if(itr->propagated && (!invoke_all || is_rocattach)) continue;

            auto _scan_result = rocp_reg_scan_for_tools();

            // rocprofiler_set_api_table has been found and we have pass the API data
            auto _activate_rocprofiler = (_scan_result.set_api_table_fn != nullptr);

            if(_activate_rocprofiler)
            {
                existing_scanned_data = _scan_result;
                auto _ret             = _scan_result.set_api_table_fn(itr->common_name,
                                                          itr->lib_version,
                                                          itr->instance_value,
                                                          itr->api_tables.data(),
                                                          itr->api_tables.size());
                if(_ret != 0) return ROCP_REG_ROCPROFILER_ERROR;
                itr->propagated = true;
            }
        }
    }

    return ROCP_REG_SUCCESS;
}

struct attach_environment
{
    void set(const char* name, const char* value)
    {
        changes.emplace_back(name, common::get_env_optional(name));
        setenv(name, value, 1);
    }

    void commit() { changes.clear(); }

    ~attach_environment()
    {
        // Restore in reverse order in case a variable was set more than once.
        for(auto itr = changes.rbegin(); itr != changes.rend(); ++itr)
        {
            if(itr->second)
                setenv(itr->first.c_str(), itr->second->c_str(), 1);
            else
                unsetenv(itr->first.c_str());
        }
    }

private:
    std::vector<std::pair<std::string, std::optional<std::string>>> changes;
};

void
load_environment_buffer(const char* environment_buffer, attach_environment& environment)
{
    // environment_buffer is a null-character delimited list of name value pairs.
    // Each name and value is delimited separately.
    // The first 4 bytes contain a uint32_t count of pairs.

    if(!environment_buffer)
    {
        LOG(WARNING) << "Attachment was invoked with no environment variables provided "
                        "for what to trace.";
        return;
    }

    const uint32_t pair_count = *reinterpret_cast<const uint32_t*>(environment_buffer);
    const char*    position   = environment_buffer + sizeof(uint32_t);
    for(uint32_t pair_idx = 0; pair_idx < pair_count; ++pair_idx)
    {
        const char* name = position;
        position += strlen(name) + 1;
        const char* value = position;
        position += strlen(value) + 1;

        LOG(INFO) << "Attachment adding environment variable: " << name << "=" << value;
        environment.set(name, value);
    }
}

bool
is_attachment_library_registered()
{
    for(const auto& itr : registered)
    {
        if(itr.has_value() &&
           std::string_view{ itr->common_name } ==
               supported_library_trait<ROCP_REG_ROCATTACH>::common_name)
        {
            return true;
        }
    }
    return false;
}

// registration_mutex must be held. The SDK must receive the helper table before it loads
// an attachment tool so the existing dispatch-table presence remains the capability
// signal.
rocprofiler_register_error_code_t
propagate_attachment_table_locked(const rocp_scan_data& scan)
{
    if(!scan.set_api_table_fn) return ROCP_REG_ATTACHMENT_NOT_AVAILABLE;

    auto* itr = std::find_if(registered.begin(), registered.end(), [](const auto& entry) {
        return entry && std::string_view{ entry->common_name } ==
                            supported_library_trait<ROCP_REG_ROCATTACH>::common_name;
    });
    if(itr == registered.end()) return ROCP_REG_ATTACHMENT_NOT_AVAILABLE;

    existing_scanned_data = scan;
    if(itr->value().propagated) return ROCP_REG_SUCCESS;

    auto& entry = itr->value();
    auto  ret   = scan.set_api_table_fn(entry.common_name,
                                     entry.lib_version,
                                     entry.instance_value,
                                     entry.api_tables.data(),
                                     entry.api_tables.size());
    if(ret != 0) return ROCP_REG_ROCPROFILER_ERROR;
    entry.propagated = true;
    return ROCP_REG_SUCCESS;
}

constexpr auto offset_factor = 64 / std::max<size_t>(ROCP_REG_LAST, 8);

rocprofiler_register_error_code_t
register_functor(const char*                                 common_name,
                 rocprofiler_register_import_func_t          import_func,
                 uint32_t                                    lib_version,
                 void**                                      api_tables,
                 uint64_t                                    api_table_length,
                 rocprofiler_register_library_indentifier_t* register_id)
{
    rocp_import* _import_match = nullptr;
    for(auto& itr : import_info)
    {
        if(itr.common_name == common_name)
        {
            _import_match = &itr;
            break;
        }
    }

    // not a supported library name
    if(!_import_match || _import_match->library_idx == ROCP_REG_LAST)
        return ROCP_REG_UNSUPPORTED_API;

    if(instance_counters.at(_import_match->library_idx) >= offset_factor)
        return ROCP_REG_EXCESS_API_INSTANCES;

    auto  _instance_val = instance_counters.at(_import_match->library_idx)++;
    auto& _bits         = *reinterpret_cast<bitset_t*>(&register_id->handle);
    _bits = bitset_t{ (offset_factor * _import_match->library_idx) + _instance_val };

    auto* reginfo = rocp_add_registered_library_api_table(common_name,
                                                          import_func,
                                                          lib_version,
                                                          api_tables,
                                                          api_table_length,
                                                          _instance_val);

    LOG_IF(WARNING, !reginfo) << fmt::format(
        "rocprofiler-register failed to create registration info for "
        "{} version {} (instance {})",
        common_name,
        lib_version,
        _instance_val);

    return ROCP_REG_SUCCESS;
};
}  // namespace

extern "C" {
rocprofiler_register_error_code_t
rocprofiler_register_library_api_table(
    const char*                                 common_name,
    rocprofiler_register_import_func_t          import_func,
    uint32_t                                    lib_version,
    void**                                      api_tables,
    uint64_t                                    api_table_length,
    rocprofiler_register_library_indentifier_t* register_id)
{
    if(api_table_length < 1) return ROCP_REG_BAD_API_TABLE_LENGTH;

    rocprofiler_register::logging::initialize();

    // rocprofiler-register is disabled via environment
    if(!common::get_env("ROCPROFILER_REGISTER_ENABLED", true))
    {
        LOG(INFO) << "rocprofiler-register disabled via ROCPROFILER_REGISTER_ENABLED=0";
        return ROCP_REG_NO_TOOLS;
    }

    auto _lk = common::checked_lock{ registration_mutex };
    if(_lk.recursive) return ROCP_REG_DEADLOCK;

    auto _scan_result = rocp_reg_scan_for_tools();

    // rocprofiler library is dlopened and we have the functor to pass the API data
    auto _activate_rocprofiler = (_scan_result.set_api_table_fn != nullptr);

#if defined(ROCP_REG_DEFAULT_ATTACHMENT) && ROCP_REG_DEFAULT_ATTACHMENT != 0
    constexpr auto default_attachment_enabled = true;
#else
    constexpr auto default_attachment_enabled = false;
#endif

    auto _attachment_enabled =
        common::get_env("ROCP_TOOL_ATTACH", default_attachment_enabled);

    rocp_import* _import_match = nullptr;
    for(auto& itr : import_info)
    {
        if(itr.common_name == common_name)
        {
            _import_match = &itr;
            break;
        }
    }

    // not a supported library name
    if(!_import_match || _import_match->library_idx == ROCP_REG_LAST)
        return ROCP_REG_UNSUPPORTED_API;

    if(import_func != nullptr &&
       common::get_env<bool>("ROCPROFILER_REGISTER_SECURE", false))
    {
        auto _import_func_addr  = reinterpret_cast<uintptr_t>(import_func);
        auto _segment_addresses = binary::get_segment_addresses();
        auto _in_address_range  = [](uintptr_t                                 _addr,
                                    const std::vector<binary::address_range>& _range) {
            for(auto ritr : _range)
            {
                if(_addr >= ritr.start && _addr < ritr.last) return true;
            }
            return false;
        };

        // check that the address of the import function is within the expected library
        // name
        bool _valid_addr = false;
        for(const auto& itr : _segment_addresses)
        {
            if(_in_address_range(_import_func_addr, itr.ranges))
            {
                if(std::regex_search(fs::path{ itr.filepath }.filename().string(),
                                     std::regex{ _import_match->library_name.data() }))
                {
                    _valid_addr = true;
                }
            }
        }

        // the library provided
        if(!_valid_addr) return ROCP_REG_INVALID_API_ADDRESS;
    }

    // if ROCP_REG_LAST > 8, then we can no longer encode 8 instances per lib
    // because we ran out of bits (i.e. max of 8 * 8 = 64)
    static_assert((offset_factor * ROCP_REG_LAST) <= sizeof(uint64_t) * 8,
                  "ROCP_REG_LAST has exceeded the max allowable size");

    // too many instances of the same library
    if(instance_counters.at(_import_match->library_idx) >= offset_factor)
        return ROCP_REG_EXCESS_API_INSTANCES;

    auto  _instance_val = instance_counters.at(_import_match->library_idx)++;
    auto& _bits         = *reinterpret_cast<bitset_t*>(&register_id->handle);
    _bits = bitset_t{ (offset_factor * _import_match->library_idx) + _instance_val };

    // if attachment is enabled the HSA API table should be forwarded to the attachment
    // library
    if(_attachment_enabled && _import_match->library_idx == ROCP_REG_HSA)
    {
        auto attach_anchors = get_attach_library_anchors();
        LOG(INFO) << "attach library search directories: "
                  << format_library_candidates(attach_anchors);

        auto loaded_attach_library =
            load_library(get_default_library_candidates<rocprofiler_attach_load_trait>(),
                         rocprofiler_attach_lib_register_entrypoint,
                         attach_anchors);
        attach_library_directory =
            get_library_directory(loaded_attach_library.entrypoint);
        LOG_IF(INFO, !attach_library_directory.empty())
            << "attach library directory: " << attach_library_directory;
        LOG_IF(WARNING,
               !attach_library_directory.empty() &&
                   !has_library_candidate<rocprofiler_sdk_load_trait>(
                       attach_library_directory))
            << "the attach library loaded from " << attach_library_directory
            << " has no rocprofiler-sdk library in the same directory. The "
               "rocprofiler-sdk library loaded on attach may not match it.";

        if(!loaded_attach_library.handle)
        {
            // Attachment support is optional. If a startup SDK is already available,
            // preserve normal startup profiling even when the helper is missing or
            // incompatible.
            if(_activate_rocprofiler)
            {
                LOG(WARNING)
                    << "Attachment is enabled, but the attachment helper could not be "
                       "loaded. "
                       "Attachment will be unavailable; startup profiling will continue.";
            }
            else
            {
                LOG(ERROR)
                    << "Proxy queues for attachment are enabled, but the attach library "
                       "was not found or able to be loaded. The attaching profiler will "
                       "not "
                       "be able to profile anything that requires proxy queues.";
                return ROCP_REG_ATTACHMENT_NOT_AVAILABLE;
            }
        }
        else
        {
            rocprofiler_attach_set_api_table_t rocprofiler_attach_set_api_table_fn =
                nullptr;
            *(void**) (&rocprofiler_attach_set_api_table_fn) =
                loaded_attach_library.entrypoint;

            if(!rocprofiler_attach_set_api_table_fn)
            {
                LOG(ERROR) << "Proxy queues for attachment are enabled, but the attach "
                              "library's "
                              "entry point was not found. The attaching profiler will "
                              "not be able "
                              "to profile anything that requires proxy queues.";
                return ROCP_REG_ATTACHMENT_NOT_AVAILABLE;
            }

            // Pass a functor to the attach library that it can use to pass back its own
            // API table to us. This approach simplifies the interface and avoids having
            // to modify the deadlock protection of this function.

            auto _ret = rocprofiler_attach_set_api_table_fn(common_name,
                                                            lib_version,
                                                            _instance_val,
                                                            api_tables,
                                                            api_table_length,
                                                            &register_functor);
            if(_ret != 0)
            {
                LOG(ERROR)
                    << "Proxy queues for attachment are enabled, but attach library "
                       "registration returned an error: "
                    << _ret
                    << ". The attaching profiler may not be able to profile anything "
                       "that requires proxy queues.";
                return ROCP_REG_ROCPROFILER_ERROR;
            }

            if(_activate_rocprofiler)
            {
                // Publish rocattach before HSA so the SDK adopts the helper's queue
                // ownership instead of installing competing queue-creation hooks.
                auto status = propagate_attachment_table_locked(_scan_result);
                if(status != ROCP_REG_SUCCESS) return status;
            }

            LOG(INFO) << "Successfully registered for proxy queue creation";
        }
    }

    auto* reginfo = rocp_add_registered_library_api_table(common_name,
                                                          import_func,
                                                          lib_version,
                                                          api_tables,
                                                          api_table_length,
                                                          _instance_val);

    LOG_IF(WARNING, !reginfo) << fmt::format(
        "rocprofiler-register failed to create registration info for "
        "{} version {} (instance {})",
        common_name,
        lib_version,
        _instance_val);

    if(_bits.to_ulong() != register_id->handle)
        throw std::runtime_error("error encoding register_id");

    if(_activate_rocprofiler)
    {
        existing_scanned_data = _scan_result;
        auto _ret             = _scan_result.set_api_table_fn(
            common_name, lib_version, _instance_val, api_tables, api_table_length);
        if(_ret != 0) return ROCP_REG_ROCPROFILER_ERROR;

        if(reginfo) (*reginfo)->propagated = true;
    }
    else
    {
        return ROCP_REG_NO_TOOLS;
    }

    return ROCP_REG_SUCCESS;
}

const char*
rocprofiler_register_error_string(rocprofiler_register_error_code_t _ec)
{
    return rocprofiler_register_error_string(
        _ec, std::make_index_sequence<ROCP_REG_ERROR_CODE_END>{});
}

rocprofiler_register_error_code_t
rocprofiler_register_iterate_registration_info(
    rocprofiler_register_registration_info_cb_t callback,
    void*                                       data)
{
    for(const auto& itr : registered)
    {
        if(itr)
        {
            auto _info = rocprofiler_register_registration_info_t{
                .size             = sizeof(rocprofiler_register_registration_info_t),
                .common_name      = itr->common_name,
                .lib_version      = itr->lib_version,
                .api_table_length = itr->api_tables.size()
            };
            // invoke callback and break if the caller does not return zero
            if(callback(&_info, data) != ROCP_REG_SUCCESS) break;
        }
    }

    return ROCP_REG_SUCCESS;
}

//
//  This function can be invoked by ptrace
rocprofiler_register_error_code_t
rocprofiler_register_invoke_nonpropagated_registrations() ROCPROFILER_REGISTER_PUBLIC_API;

rocprofiler_register_error_code_t
rocprofiler_register_invoke_nonpropagated_registrations()
{
    return rocp_invoke_registrations(false);
}

//
//  This function can be invoked by ptrace
rocprofiler_register_error_code_t
rocprofiler_register_invoke_all_registrations() ROCPROFILER_REGISTER_PUBLIC_API;

// This function can be invoked by ptrace
rocprofiler_register_error_code_t
rocprofiler_register_invoke_prestore_loads() ROCPROFILER_REGISTER_PUBLIC_API;

rocprofiler_register_error_code_t
rocprofiler_register_invoke_all_registrations()
{
    return rocp_invoke_registrations(true);
}

rocprofiler_register_error_code_t
rocprofiler_register_attach(const char* environment_buffer,
                            const char* tool_lib_path) ROCPROFILER_REGISTER_PUBLIC_API;

rocprofiler_register_error_code_t
rocprofiler_register_detach() ROCPROFILER_REGISTER_PUBLIC_API;

//
//  This function can be invoked by ptrace
rocprofiler_register_error_code_t
rocprofiler_register_attach(const char* environment_buffer, const char* tool_lib_path)
{
    // If the attachment library has not been loaded when attach is called, tracing
    // that relies on proxy queues will fail (e.g. kernel tracing).
    // Log error and abort.
    if(!is_attachment_library_registered())
    {
        LOG(ERROR)
            << "rocprofiler-register attach was invoked, but the rocprofiler-attach "
               "library was never loaded. Start the app with environment variable "
               "ROCP_TOOL_ATTACH=1 or build rocprofiler-register with cmake option "
               "ROCP_REG_DEFAULT_ATTACHMENT=ON";
        return ROCP_REG_ATTACHMENT_NOT_AVAILABLE;
    }

    static auto prev_tool_lib_path = std::string{};

    if(tool_lib_path == nullptr || std::string_view{ tool_lib_path }.empty())
        return ROCP_REG_INVALID_ARGUMENT;

    if(!prev_tool_lib_path.empty() && prev_tool_lib_path != tool_lib_path)
    {
        LOG(WARNING) << "rocprofiler_register_attach invoked with a different "
                        "tool_lib_path ("
                     << tool_lib_path
                     << ") than a previous attach (previous=" << prev_tool_lib_path
                     << "). This is not supported.";
        return ROCP_REG_INVALID_ARGUMENT;
    }

    LOG(INFO) << "rocprofiler_register_attach started with tool_lib_path: "
              << tool_lib_path;

    auto environment = attach_environment{};
    load_environment_buffer(environment_buffer, environment);

    // No previous tool library was attached
    if(prev_tool_lib_path.empty())
    {
        // Released external librocdxg packages keep one unrefcounted global topology
        // snapshot. Enumerating during late attach can release a snapshot still used by
        // the running HSA runtime. Set the existing WSL safety marker before loading the
        // SDK because its topology enumeration can run before the rocattach table is
        // delivered. Attachment client ownership is tracked separately and does not
        // inspect this marker.
        constexpr auto attachment_marker = "ROCPROFILER_REGISTER_TOOL_ATTACHED";
        auto           previous_marker   = common::get_env_optional(attachment_marker);
        auto           marker_scope      = common::scope_destructor{ [&]() {
            if(previous_marker)
                common::set_env(attachment_marker, *previous_marker, 1);
            else
                unsetenv(attachment_marker);
        } };
        common::set_env(attachment_marker, true, 1);

        if(existing_scanned_data.set_api_table_fn == nullptr)
        {
            auto sdk_library =
                common::get_env("ROCPROFILER_REGISTER_LIBRARY", std::string{});
            std::tie(existing_scanned_data.handle,
                     existing_scanned_data.set_api_table_fn,
                     existing_scanned_data.attach_fn,
                     existing_scanned_data.detach_fn) =
                rocp_load_rocprofiler_lib(sdk_library);
        }
        if(existing_scanned_data.set_api_table_fn == nullptr ||
           existing_scanned_data.attach_fn == nullptr)
            return ROCP_REG_ATTACHMENT_NOT_AVAILABLE;

        {
            auto lock = common::checked_lock{ registration_mutex };
            if(lock.recursive) return ROCP_REG_DEADLOCK;
            auto status = propagate_attachment_table_locked(existing_scanned_data);
            if(status != ROCP_REG_SUCCESS) return status;
        }

        auto configure_tools         = rocprofiler_configure_attachment_tools_t{};
        *(void**) (&configure_tools) = dlsym(
            existing_scanned_data.handle ? existing_scanned_data.handle : RTLD_DEFAULT,
            "rocprofiler_internal_configure_attachment_tools_v1");

        auto sdk_owner   = Dl_info{};
        auto entry_owner = Dl_info{};
        if(configure_tools == nullptr ||
           dladdr(reinterpret_cast<const void*>(existing_scanned_data.set_api_table_fn),
                  &sdk_owner) == 0 ||
           dladdr(reinterpret_cast<const void*>(configure_tools), &entry_owner) == 0 ||
           sdk_owner.dli_fbase != entry_owner.dli_fbase)
        {
            LOG(ERROR)
                << "The active rocprofiler-sdk does not provide the versioned internal "
                   "attachment-tool configuration entry point";
            return ROCP_REG_ATTACHMENT_NOT_AVAILABLE;
        }

        auto configure_status = configure_tools(tool_lib_path);
        if(configure_status != 0)
        {
            LOG(ERROR) << "Failed to configure attachment tool " << tool_lib_path
                       << ": rocprofiler-sdk status " << configure_status;
            return ROCP_REG_ROCPROFILER_ERROR;
        }
    }

    if(existing_scanned_data.attach_fn == nullptr)
        return ROCP_REG_ATTACHMENT_NOT_AVAILABLE;

    LOG(INFO) << "rocprofiler-sdk attach starting...";
    auto _ret = existing_scanned_data.attach_fn();

    LOG(INFO) << "rocprofiler-sdk attach completed.";

    switch(_ret)
    {
        case ROCP_ATTACH_RESULT_SUCCESS:
            if(prev_tool_lib_path.empty()) prev_tool_lib_path = tool_lib_path;
            // Rollback is only for failed attaches. Detach does not restore the
            // environment changes from a successful attach.
            environment.commit();
            return ROCP_REG_SUCCESS;
        case ROCP_ATTACH_RESULT_CONFIG_MISMATCH: return ROCP_REG_ATTACH_CONFIG_MISMATCH;
        case ROCP_ATTACH_RESULT_KERNEL_INCLUDE_MISMATCH:
            return ROCP_REG_ATTACH_KERNEL_INCLUDE_MISMATCH;
        case ROCP_ATTACH_RESULT_KERNEL_EXCLUDE_MISMATCH:
            return ROCP_REG_ATTACH_KERNEL_EXCLUDE_MISMATCH;
        case ROCP_ATTACH_RESULT_KERNEL_RANGE_MISMATCH:
            return ROCP_REG_ATTACH_KERNEL_RANGE_MISMATCH;
        default: return ROCP_REG_ROCPROFILER_ERROR;
    }
}

//
//  This function can be invoked by ptrace
rocprofiler_register_error_code_t
rocprofiler_register_detach()
{
    LOG(INFO) << "rocprofiler_register_detach started";

    if(!is_attachment_library_registered())
    {
        LOG(ERROR)
            << "rocprofiler-register detach was invoked, but the rocprofiler-attach "
               "library was never loaded. Start the app with environment variable "
               "ROCP_TOOL_ATTACH=1 or build rocprofiler-register with cmake option "
               "ROCP_REG_DEFAULT_ATTACHMENT=ON";
        return ROCP_REG_ATTACHMENT_NOT_AVAILABLE;
    }

    if(existing_scanned_data.detach_fn)
    {
        LOG(INFO) << "rocprofiler-sdk detach starting...";
        existing_scanned_data.detach_fn();
        LOG(INFO) << "rocprofiler-sdk detach completed.";
    }
    else
    {
        LOG(ERROR) << "detach entry point is NULL";
        return ROCP_REG_ATTACHMENT_NOT_AVAILABLE;
    }

    return ROCP_REG_SUCCESS;
    // auto _scan_result = rocp_reg_scan_for_tools();
    // if(!_scan_result.detach_fn) return ROCP_REG_NO_TOOLS;

    // LOG(INFO) << "rocprofiler-sdk detach starting...";
    // auto _ret = _scan_result.detach_fn();

    // LOG(INFO) << "rocprofiler-sdk detach completed.";
    // return (_ret == 0) ? ROCP_REG_SUCCESS : ROCP_REG_ROCPROFILER_ERROR;
}
}
