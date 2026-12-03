// MIT License
//
// Copyright (c) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#define _GNU_SOURCE 1

#include "lib/rocprofiler-sdk/registration.hpp"
#include "lib/aqlprofile/aqlprofile.hpp"
#include "lib/common/container/stable_vector.hpp"
#include "lib/common/dl.hpp"
#include "lib/common/elf_utils.hpp"
#include "lib/common/environment.hpp"
#include "lib/common/filesystem.hpp"
#include "lib/common/logging.hpp"
#include "lib/common/scope_destructor.hpp"
#include "lib/common/static_object.hpp"
#include "lib/common/static_tl_object.hpp"
#include "lib/rocprofiler-sdk/agent.hpp"
#include "lib/rocprofiler-sdk/code_object/code_object.hpp"
#include "lib/rocprofiler-sdk/context/context.hpp"
#include "lib/rocprofiler-sdk/context/correlation_id.hpp"
#include "lib/rocprofiler-sdk/hip/event.hpp"
#include "lib/rocprofiler-sdk/hip/graph.hpp"
#include "lib/rocprofiler-sdk/hip/hip.hpp"
#include "lib/rocprofiler-sdk/hip/stream.hpp"
#include "lib/rocprofiler-sdk/hipfile/hipfile.hpp"
#include "lib/rocprofiler-sdk/hsa/async_copy.hpp"
#include "lib/rocprofiler-sdk/hsa/hsa.hpp"
#include "lib/rocprofiler-sdk/hsa/memory_allocation.hpp"
#include "lib/rocprofiler-sdk/hsa/queue.hpp"
#include "lib/rocprofiler-sdk/hsa/queue_controller.hpp"
#include "lib/rocprofiler-sdk/hsa/queue_interposition.hpp"
#include "lib/rocprofiler-sdk/hsa/scratch_memory.hpp"
#include "lib/rocprofiler-sdk/intercept_table.hpp"
#include "lib/rocprofiler-sdk/internal_threading.hpp"
#include "lib/rocprofiler-sdk/kernel_replay/memory_tracker.hpp"
#include "lib/rocprofiler-sdk/kfd/kfd.hpp"
#include "lib/rocprofiler-sdk/kfd/signal_less_gate.hpp"
#include "lib/rocprofiler-sdk/marker/marker.hpp"
#include "lib/rocprofiler-sdk/ompt.hpp"
#include "lib/rocprofiler-sdk/pc_sampling/code_object.hpp"
#include "lib/rocprofiler-sdk/pc_sampling/service.hpp"
#include "lib/rocprofiler-sdk/rccl/rccl.hpp"
#include "lib/rocprofiler-sdk/registration/attach.hpp"
#include "lib/rocprofiler-sdk/registration/iterate.hpp"
#include "lib/rocprofiler-sdk/registration/late.hpp"
#include "lib/rocprofiler-sdk/rocdecode/rocdecode.hpp"
#include "lib/rocprofiler-sdk/rocjpeg/rocjpeg.hpp"
#include "lib/rocprofiler-sdk/rocshmem/rocshmem.hpp"
#include "lib/rocprofiler-sdk/runtime_initialization.hpp"

#include <rocprofiler-sdk/context.h>
#include <rocprofiler-sdk/experimental/registration.h>
#include <rocprofiler-sdk/ext_version.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/hip.h>
#include <rocprofiler-sdk/hsa.h>
#include <rocprofiler-sdk/marker.h>
#include <rocprofiler-sdk/ompt.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/version.h>
#include <rocprofiler-sdk/cxx/details/tokenize.hpp>
#include <rocprofiler-sdk/cxx/utility.hpp>

#include <fmt/format.h>

#include <dlfcn.h>
#include <link.h>
#include <unistd.h>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_set>
#include <vector>

extern "C" {
#pragma weak rocprofiler_configure

extern rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t, const char*, uint32_t, rocprofiler_client_id_t*);

#if defined(CODECOV) && CODECOV > 0
extern void
__gcov_dump(void);
#endif
}

namespace rocprofiler
{
namespace registration
{
namespace
{
namespace fs = ::rocprofiler::common::filesystem;

bool
resolved_exists(std::string_view fname)
{
    if(fs::is_symlink(fname))
    {
        // NOTE: Use of ROCP_CI_LOG(WARNING) causes segfault. Likely bc glog is not fully
        // initialized
        auto _errc      = std::error_code{};
        auto _symlinked = fs::read_symlink(fname, _errc);
        if(_errc && _symlinked.empty())
        {
            ROCP_WARNING << fmt::format("Symbolic link '{}' returned error code {} :: {}",
                                        fname,
                                        _errc.value(),
                                        _errc.message());
            return false;
        }
        else if(_errc && !_symlinked.empty())
        {
            ROCP_WARNING << fmt::format("Symbolic link '{}' -> '{}' returned error code {} :: {}",
                                        fname,
                                        _symlinked.string(),
                                        _errc.value(),
                                        _errc.message());
            return false;
        }

        if(_symlinked.is_relative()) _symlinked = fs::path{fname}.parent_path() / _symlinked;

        ROCP_TRACE << fmt::format("Symbolic link:\n\t{}\n\t\t-> {}", fname, _symlinked.string());

        if(!fs::exists(_symlinked))
        {
            ROCP_WARNING << fmt::format("{} is broken symbolic link", fname);
            return false;
        }

        return resolved_exists(fs::absolute(_symlinked).string());
    }

    return fs::exists(fname);
}

fs::path
normalized_library_path(const fs::path& path)
{
    auto ec       = std::error_code{};
    auto resolved = fs::weakly_canonical(path, ec);
    return (ec) ? path.lexically_normal() : resolved;
}

bool
same_library_path(const fs::path& lhs, const fs::path& rhs)
{
    auto ec = std::error_code{};
    if(fs::equivalent(lhs, rhs, ec)) return true;

    return normalized_library_path(lhs) == normalized_library_path(rhs);
}

auto
get_this_library_path()
{
    const auto libnames = std::vector<std::string>{
        fmt::format("librocprofiler-sdk.so.{}.{}.{}",
                    ROCPROFILER_VERSION_MAJOR,
                    ROCPROFILER_VERSION_MINOR,
                    ROCPROFILER_VERSION_PATCH),
        fmt::format("librocprofiler-sdk.so.{}", ROCPROFILER_SOVERSION),
        "librocprofiler-sdk.so",
    };

    if(auto _this_lib_path =
           common::dl::get_symbol_path(libnames,
                                       "rocprofiler_set_api_table",
                                       reinterpret_cast<const void*>(rocprofiler_set_api_table),
                                       true);
       _this_lib_path)
        return *_this_lib_path;

    for(const auto& libname : libnames)
    {
        if(auto _this_lib_path = common::dl::get_linked_path(libname, {RTLD_NOLOAD | RTLD_LAZY});
           _this_lib_path)
        {
            if(!resolved_exists(*_this_lib_path))
            {
                ROCP_CI_LOG(FATAL) << fmt::format("{} resolved path '{}' does not exist",
                                                  libname,
                                                  fs::absolute(fs::path{*_this_lib_path}).string());
            }
            return fs::canonical(fs::path{*_this_lib_path}).string();
        }
    }

    ROCP_CI_LOG(WARNING) << fmt::format(
        "{} could not locate itself in the list of loaded libraries",
        fmt::join(libnames.begin(), libnames.end(), "/"));

    return std::string{};
}

void
set_rocprofiler_register_library()
{
    // this function sets the ROCPROFILER_REGISTER_LIBRARY env var to the path of this library
    // to ensure that rocprofiler-register will always use this instance of the rocprofiler-sdk
    // library.

    static auto _once = std::once_flag{};
    std::call_once(_once, []() {
        init_logging();
        auto _this_library_path = get_this_library_path();
        ROCP_INFO << fmt::format("rocprofiler-sdk library path: '{}'", _this_library_path);
        // opt out of setting the ROCPROFILER_REGISTER_LIBRARY env var
        auto enabled = common::get_env("ROCPROFILER_SET_ROCPROFILER_REGISTER_LIBRARY", true);
        // ensures that rocprofiler-register uses this library path
        if(!_this_library_path.empty() && enabled)
        {
            // used to check for conflicts if already set
            auto _existing = common::get_env("ROCPROFILER_REGISTER_LIBRARY", std::string{});
            if(_existing.empty() ||
               common::get_env("ROCPROFILER_FORCE_ROCPROFILER_REGISTER_LIBRARY", false))
            {
                common::set_env("ROCPROFILER_REGISTER_LIBRARY", _this_library_path, 1);
            }
            else
            {
                // only report conflict if existing value differs from this library path
                auto _existing_path     = fs::path{_existing};
                auto _current_path      = fs::path{_this_library_path};
                auto _existing_resolved = normalized_library_path(_existing_path);
                ROCP_CI_LOG_IF(WARNING,
                               _existing_path.is_absolute() &&
                                   !same_library_path(_existing_path, _current_path))
                    << fmt::format(
                           "ROCPROFILER_REGISTER_LIBRARY is already set to '{}' (resolves to "
                           "'{}'), not overriding with '{}'",
                           _existing,
                           _existing_resolved.string(),
                           _current_path.string());
            }
        }
    });
}

// invoke all rocprofiler_configure symbols
bool
invoke_client_configures();

// invoke initialize functions returned from rocprofiler_configure
bool
invoke_client_initializers();

// invoke finalize functions returned from rocprofiler_configure
bool
invoke_client_finalizers();

// explicitly invoke the finalize function of a specific client
void invoke_client_finalizer(rocprofiler_client_id_t);

auto*
get_status()
{
    static auto*& _v =
        common::static_object<std::pair<std::atomic<int>, std::atomic<int>>>::construct(0, 0);
    return _v;
}

struct attach_status
{
    // Process-wide infrastructure state.
    std::atomic<bool> table_available{false};
    std::atomic<bool> hsa_interception_active{false};

    // Retained-client state (temporary) and per-attach session state.
    std::atomic<bool> client_loaded{false};
    std::atomic<bool> session_active{false};
};

auto*
get_attach_status()
{
    static auto*& _v = common::static_object<attach_status>::construct();
    return _v;
}

RocAttachDispatchTable*&
get_attach_api_table()
{
    static auto* value = static_cast<RocAttachDispatchTable*>(nullptr);
    return value;
}

bool&
get_initializing_attachment_client()
{
    static thread_local bool value = false;
    return value;
}

auto&
get_invoked_configures()
{
    static auto _v = std::unordered_set<rocprofiler_configure_func_t>{};
    return _v;
}

auto*
get_forced_configures()
{
    using configure_func_set_t = std::unordered_set<rocprofiler_configure_func_t>;
    static auto*& _v =
        common::static_object<common::Synchronized<configure_func_set_t>>::construct();
    return _v;
}

std::vector<std::string>
get_link_map()
{
    auto  chain  = std::vector<std::string>{};
    void* handle = dlopen(nullptr, RTLD_LAZY | RTLD_NOLOAD);

    if(handle)
    {
        struct link_map* link_map_v = nullptr;
        dlinfo(handle, RTLD_DI_LINKMAP, &link_map_v);
        struct link_map* next_link = link_map_v->l_next;
        while(next_link)
        {
            if(next_link->l_name != nullptr && !std::string_view{next_link->l_name}.empty())
            {
                chain.emplace_back(next_link->l_name);
            }
            next_link = next_link->l_next;
        }
    }

    return chain;
}

enum class client_role : uint8_t
{
    discovered,
    forced,
    attachment,
    declined_attachment,
};

struct client_library
{
    client_library() = default;
    ~client_library()
    {
        delete configure_result;
        delete configure_attach_result;
    }

    client_library(const client_library&)       = delete;
    client_library(client_library&& v) noexcept = default;

    client_library& operator=(const client_library&) = delete;
    client_library& operator=(client_library&&) noexcept = delete;

    std::string                                 name                    = {};
    client_role                                 role                    = client_role::discovered;
    void*                                       dlhandle                = nullptr;
    decltype(::rocprofiler_configure)*          configure_func          = nullptr;
    decltype(::rocprofiler_configure_attach)*   configure_attach_func   = nullptr;
    rocprofiler_tool_configure_result_t*        configure_result        = nullptr;
    rocprofiler_tool_configure_attach_result_t* configure_attach_result = nullptr;
    rocprofiler_client_id_t                     internal_client_id      = {};
    rocprofiler_client_id_t                     mutable_client_id       = {};

    std::string_view get_name() const
    {
        if(mutable_client_id.name)
            return mutable_client_id.name;
        else if(internal_client_id.name)
            return internal_client_id.name;
        else
            return name;
    }

    friend bool operator==(const client_library& lhs, const client_library& rhs)
    {
        auto _cfg_func_match = std::tie(lhs.configure_func, lhs.configure_attach_func) ==
                               std::tie(rhs.configure_func, rhs.configure_attach_func);

        auto _has_results = [](auto* result, auto* attach_result) {
            return (result != nullptr) || (attach_result != nullptr);
        };

        auto _lhs_has_results = _has_results(lhs.configure_result, lhs.configure_attach_result);
        auto _rhs_has_results = _has_results(rhs.configure_result, rhs.configure_attach_result);

        // if either client does not have configure results yet, only compare the configure
        // functions
        if(!_lhs_has_results || !_rhs_has_results) return _cfg_func_match;

        // if both clients have configure results, compare the configure results as well
        auto _cfg_result_match = std::tie(lhs.configure_result, lhs.configure_attach_result) ==
                                 std::tie(rhs.configure_result, rhs.configure_attach_result);

        return (_cfg_func_match || _cfg_result_match);
    }
};

using client_library_vec_t = common::container::stable_vector<std::optional<client_library>>;

template <typename Tp>
decltype(auto)
emplace_client(Tp&                                 data,
               std::string_view                    _name,
               void*                               _dlhandle,
               rocprofiler_configure_func_t        _cfg_func,
               rocprofiler_configure_attach_func_t _attach_func,
               client_role                         _role = client_role::discovered)
{
    _attach_func = resolve_attach_for_configure(_cfg_func, _attach_func);

    constexpr auto client_id_size = sizeof(rocprofiler_client_id_t);
    uint32_t       _prio          = get_client_offset() + data.size();
    auto           _client_v      = client_library{std::string{_name},
                                    _role,
                                    _dlhandle,
                                    _cfg_func,
                                    _attach_func,
                                    nullptr,
                                    nullptr,
                                    rocprofiler_client_id_t{client_id_size, nullptr, _prio},
                                    rocprofiler_client_id_t{client_id_size, nullptr, _prio}};

    // return existing client if evaluates to equal
    for(auto& itr : data)
    {
        if(itr && *itr == _client_v)
        {
            ROCP_INFO << fmt::format(
                "found matching client library for '{}' :: {}", _name, itr->get_name());
            return itr;
        }
    }

    ROCP_INFO << fmt::format("registering new client library '{}'", _name);
    auto& client = data.emplace_back(std::move(_client_v));
    return client;
}

// set when a ROCP_TOOL_LIBRARIES library could not be loaded. It is never reset: the clients are
// found once per process (get_clients) and rocprofiler-register requires the same tool library on
// every attach, so a later attach cannot load a different set of libraries.
bool&
get_tool_library_load_failed()
{
    static auto _v = false;
    return _v;
}

client_library_vec_t
find_clients()
{
    auto data = client_library_vec_t{};

    // configure functions of ROCP_TOOL_LIBRARIES libraries which are not used because another
    // library in the list could not be loaded
    auto rejected_configure_funcs = std::unordered_set<rocprofiler_configure_func_t>{};

    auto is_unique_configure_func = [&data, &rejected_configure_funcs](auto* _cfg_func) {
        if(rejected_configure_funcs.count(_cfg_func) > 0) return false;
        for(const auto& itr : data)
        {
            if(itr && itr->configure_func && itr->configure_func == _cfg_func) return false;
        }
        return true;
    };

    auto rocprofiler_configure_dlsym = [](auto _handle) {
        decltype(::rocprofiler_configure)* _sym = nullptr;
        *(void**) (&_sym)                       = dlsym(_handle, "rocprofiler_configure");
        return _sym;
    };

    auto rocprofiler_configure_attach_dlsym = [](auto _handle) {
        decltype(::rocprofiler_configure_attach)* _sym = nullptr;
        *(void**) (&_sym) = dlsym(_handle, "rocprofiler_configure_attach");
        return _sym;
    };

    if(get_forced_configures())
    {
        get_forced_configures()->rlock([&data,
                                        &is_unique_configure_func](const auto& _forced_configures) {
            for(auto cfg : _forced_configures)
            {
                if(is_unique_configure_func(cfg))
                {
                    ROCP_INFO << "adding forced configure";
                    emplace_client(data, "(forced)", nullptr, cfg, nullptr, client_role::forced);
                }
            }
        });
    }

    auto get_env_libs = []() {
        // Never honor ROCP_TOOL_LIBRARIES in a secure-execution context (setuid/
        // setgid binaries, file capabilities, etc.). Otherwise an unprivileged
        // local user could inject an arbitrary shared library (via dlopen) into a
        // privileged process by setting this environment variable.
        if(common::is_at_secure())
        {
            ROCP_CI_LOG(WARNING) << "[ROCP_TOOL_LIBRARIES] ignoring environment variable because "
                                    "the process is running in a secure-execution context "
                                    "(AT_SECURE)";
            return std::vector<std::string>{};
        }

        return rocprofiler::sdk::parse::tokenize(
            common::get_env("ROCP_TOOL_LIBRARIES", std::string{}), ":");
    };

    auto env = get_env_libs();

    // set to true to disable elf utils optimizations
    auto optimize_elf_parsing = common::get_env("ROCPROFILER_OPTIMIZE_FIND_CLIENTS", true);

    if(!env.empty())
    {
        // ROCP_TOOL_LIBRARIES libraries which were loaded
        auto env_handles = std::vector<std::pair<std::string, void*>>{};

        // The transient marker is consumed only while discovering the client,
        // before an attachment role exists. During initialize, the thread-local
        // is_initializing_attachment_client() state is authoritative.
        const auto env_client_role = (common::get_env("ROCPROFILER_REGISTER_TOOL_ATTACHED", false))
                                         ? client_role::attachment
                                         : client_role::discovered;
        for(const auto& itr : env)
        {
            ROCP_INFO << "[ROCP_TOOL_LIBRARIES] searching " << itr << " for rocprofiler_configure";

            if(fs::exists(itr) && resolved_exists(itr))
            {
                auto elfinfo = common::elf_utils::read(itr, optimize_elf_parsing);
                if(!elfinfo.has_symbol([](std::string_view symname) {
                       return (symname == "rocprofiler_configure");
                   }))
                {
                    ROCP_CI_LOG(WARNING) << fmt::format(
                        "[ROCP_TOOL_LIBRARIES] rocprofiler-sdk tool library '{}' did not "
                        "contain rocprofiler_configure symbol (search method: ELF parsing). "
                        "Attempting dlopen anyway since the library was explicitly listed in "
                        "ROCP_TOOL_LIBRARIES",
                        itr);
                }
            }

            void* handle = dlopen(itr.c_str(), RTLD_NOLOAD | RTLD_LAZY);

            if(!handle)
            {
                ROCP_INFO << "[ROCP_TOOL_LIBRARIES] '" << itr
                          << "' is not already loaded, doing a local lazy dlopen...";
                handle = dlopen(itr.c_str(), RTLD_LOCAL | RTLD_LAZY);
                ROCP_INFO << "[ROCP_TOOL_LIBRARIES] dlopen result: " << handle;
            }

            if(!handle)
            {
                const auto* _err = dlerror();
                ROCP_ERROR << "[ROCP_TOOL_LIBRARIES] error dlopening '" << itr
                           << "': " << ((_err) ? _err : "unknown error");
                get_tool_library_load_failed() = true;
                continue;
            }

            env_handles.emplace_back(itr, handle);
        }

        // A library which could not be loaded fails the whole list: none of the libraries are
        // used as tools, but the application continues
        if(get_tool_library_load_failed())
        {
            ROCP_ERROR << "[ROCP_TOOL_LIBRARIES] no tool library in '"
                       << common::get_env("ROCP_TOOL_LIBRARIES", std::string{})
                       << "' will be used because at least one could not be loaded";

            for(const auto& [itr, handle] : env_handles)
            {
                if(auto _sym = rocprofiler_configure_dlsym(handle))
                    rejected_configure_funcs.emplace(_sym);
            }
            env_handles.clear();
        }

        for(const auto& [itr, env_handle] : env_handles)
        {
            auto* handle = env_handle;
            for(const auto& ditr : data)
            {
                if(ditr->dlhandle && ditr->dlhandle == handle)
                {
                    handle = nullptr;
                    break;
                }
            }

            if(handle)
            {
                auto _sym        = rocprofiler_configure_dlsym(handle);
                auto _attach_sym = rocprofiler_configure_attach_dlsym(handle);
                // FATAL bc they explicitly said this was a tool library
                ROCP_CI_LOG_IF(WARNING, !_sym)
                    << "[ROCP_TOOL_LIBRARIES] rocprofiler-sdk tool library '" << itr
                    << "' did not contain rocprofiler_configure symbol (search method: dlsym)";
                if(_sym && is_unique_configure_func(_sym))
                    emplace_client(data, itr, handle, _sym, _attach_sym, env_client_role);
            }
        }
    }

    if(rocprofiler_configure && is_unique_configure_func(rocprofiler_configure))
        emplace_client(data, "unknown", nullptr, rocprofiler_configure, nullptr);

    auto _default_configure        = rocprofiler_configure_dlsym(RTLD_DEFAULT);
    auto _next_configure           = rocprofiler_configure_dlsym(RTLD_NEXT);
    auto _default_configure_attach = rocprofiler_configure_attach_dlsym(RTLD_DEFAULT);
    auto _next_configure_attach    = rocprofiler_configure_attach_dlsym(RTLD_NEXT);

    if(_default_configure && is_unique_configure_func(_default_configure))
        emplace_client(
            data, "(RTLD_DEFAULT)", nullptr, _default_configure, _default_configure_attach);

    if(_next_configure && is_unique_configure_func(_next_configure))
        emplace_client(data, "(RTLD_NEXT)", nullptr, _next_configure, _next_configure_attach);

    // if there are two "rocprofiler_configures", we need to trigger a search of all the shared
    // libraries
    if(_default_configure)
    {
        for(const auto& itr : get_link_map())
        {
            ROCP_INFO << "searching " << itr << " for 'rocprofiler_configure' symbol...";

            if(fs::exists(itr) && resolved_exists(itr))
            {
                auto elfinfo = common::elf_utils::read(itr, optimize_elf_parsing);
                if(!elfinfo.has_symbol([](std::string_view symname) {
                       return (symname == "rocprofiler_configure");
                   }))
                {
                    ROCP_TRACE << fmt::format(
                        "Shared library '{}' did not contain the 'rocprofiler_configure' symbol "
                        "(search method: ELF parsing) required by rocprofiler-sdk for tools",
                        itr);
                    continue;
                }
            }
            else
            {
                ROCP_INFO << fmt::format(
                    "Shared library '{}' either does not exist or is a broken symbolic link", itr);
                continue;
            }

            ROCP_INFO << "dlopening " << itr << " for 'rocprofiler_configure' symbol...";

            void* handle = dlopen(itr.c_str(), RTLD_LAZY | RTLD_NOLOAD);
            ROCP_ERROR_IF(handle == nullptr) << "error dlopening " << itr;

            auto* _sym        = rocprofiler_configure_dlsym(handle);
            auto* _attach_sym = rocprofiler_configure_attach_dlsym(handle);

            // symbol not found
            if(!_sym)
            {
                ROCP_INFO << "|_" << itr << " did not contain rocprofiler_configure symbol";
                continue;
            }

            // skip the configure function that was forced
            if(get_forced_configures())
            {
                const bool _exists =
                    get_forced_configures()->rlock([&_sym](const auto& _forced_configures) {
                        return (_forced_configures.find(_sym) != _forced_configures.end());
                    });

                if(_exists)
                {
                    data.front()->name                    = itr;
                    data.front()->dlhandle                = handle;
                    data.front()->internal_client_id.name = "(forced)";
                    continue;
                }
            }

            if(_sym == &rocprofiler_configure && data.size() == 1)
            {
                data.front()->name                    = itr;
                data.front()->dlhandle                = handle;
                data.front()->internal_client_id.name = "default";
            }
            else if(is_unique_configure_func(_sym))
            {
                auto& entry = emplace_client(data, itr, handle, _sym, _attach_sym);
                entry->internal_client_id.name = entry->name.c_str();
            }
        }
    }

    ROCP_INFO << __FUNCTION__ << " found " << data.size() << " clients";

    return data;
}

client_library_vec_t*
get_clients()
{
    static auto*& _v = common::static_object<client_library_vec_t>::construct(find_clients());
    return _v;
}

uint64_t
get_num_clients()
{
    uint64_t val = 0;
    if(get_clients())
    {
        for(auto& itr : *get_clients())
        {
            if(itr && itr->configure_result != nullptr) val += 1;
        }
    }
    return val;
}

using mutex_t       = std::mutex;
using scoped_lock_t = std::unique_lock<mutex_t>;

mutex_t&
get_registration_mutex()
{
    static auto _v = mutex_t{};
    return _v;
}

bool
invoke_client_configure(std::optional<client_library>& itr)
{
    if(!itr->configure_func)
    {
        ROCP_INFO << "rocprofiler::registration::invoke_client_configure() attempted to "
                     "invoke configure function from "
                  << itr->get_name() << " that had no configuration function";
        return false;
    }

    if(get_invoked_configures().find(itr->configure_func) != get_invoked_configures().end())
    {
        ROCP_INFO << "rocprofiler::registration::invoke_client_configure() attempted to "
                     "invoke configure function from "
                  << itr->get_name() << " (addr="
                  << fmt::format("{:#018x}", reinterpret_cast<uint64_t>(itr->configure_func))
                  << ") more than once";
        return false;
    }
    else
    {
        ROCP_INFO << "rocprofiler::registration::invoke_client_configure() invoking configure "
                     "function from "
                  << itr->get_name() << " (addr="
                  << fmt::format("{:#018x}", reinterpret_cast<uint64_t>(itr->configure_func))
                  << ")";
    }

    auto client_scope =
        common::scope_destructor{[client_id = itr->internal_client_id.handle]() {
                                     context::pop_client(static_cast<uint32_t>(client_id));
                                 },
                                 [client_id = itr->internal_client_id.handle]() {
                                     context::push_client(static_cast<uint32_t>(client_id));
                                 }};

    auto* _result = itr->configure_func(ROCPROFILER_VERSION,
                                        ROCPROFILER_VERSION_STRING,
                                        itr->internal_client_id.handle - get_client_offset(),
                                        &itr->mutable_client_id);

    if(_result)
    {
        itr->configure_result = new rocprofiler_tool_configure_result_t{*_result};

        if(itr->configure_attach_func)
        {
            auto* _attach_result =
                itr->configure_attach_func(ROCPROFILER_VERSION,
                                           ROCPROFILER_VERSION_STRING,
                                           itr->internal_client_id.handle - get_client_offset(),
                                           &itr->mutable_client_id);

            if(_attach_result)
            {
                itr->configure_attach_result =
                    new rocprofiler_tool_configure_attach_result_t{*_attach_result};
            }
        }

        ROCP_INFO << fmt::format("initialized tool configure for {} :: {} :: {} :: {} :: {}",
                                 itr->get_name(),
                                 sdk::utility::as_hex(itr->configure_func),
                                 sdk::utility::as_hex(itr->configure_result),
                                 sdk::utility::as_hex(itr->configure_result->initialize),
                                 sdk::utility::as_hex(itr->configure_result->finalize));
    }
    else
    {
        context::deactivate_client_contexts(itr->internal_client_id);
        context::deregister_client_contexts(itr->internal_client_id);
    }

    get_invoked_configures().emplace(itr->configure_func);

    return true;
}

bool
invoke_client_configures()
{
    if(get_init_status() > 0) return false;

    auto _lk = scoped_lock_t{get_registration_mutex()};

    ROCP_INFO << __FUNCTION__;

    if(!get_clients()) return false;

    for(auto& itr : *get_clients())
    {
        if(itr) invoke_client_configure(itr);
    }

    return true;
}

bool
invoke_client_initializer(std::optional<client_library>& itr)
{
    if(itr && itr->configure_result && itr->configure_result->initialize)
    {
        rocprofiler_client_finalize_t client_fini_func = [](rocprofiler_client_id_t _id) -> void {
            // if there is only one client, just fully finalize
            if(get_clients()->size() == 1)
                finalize();
            else
                invoke_client_finalizer(_id);
        };

        ROCP_INFO << fmt::format("invoking tool initialize for {} :: {} :: {} :: {} :: {}",
                                 itr->get_name(),
                                 sdk::utility::as_hex(itr->configure_func),
                                 sdk::utility::as_hex(itr->configure_result),
                                 sdk::utility::as_hex(itr->configure_result->initialize),
                                 sdk::utility::as_hex(itr->configure_result->finalize));
        auto attachment_role_scope = common::scope_destructor{
            []() { get_initializing_attachment_client() = false; },
            [&itr]() {
                get_initializing_attachment_client() = (itr->role == client_role::attachment);
            }};
        context::push_client(itr->internal_client_id.handle);
        itr->configure_result->initialize(client_fini_func, itr->configure_result->tool_data);
        context::pop_client(itr->internal_client_id.handle);
        // set to nullptr so initialize only gets called once
        itr->configure_result->initialize = nullptr;
    }

    return true;
}

bool
invoke_client_initializers()
{
    if(get_init_status() > 0) return false;

    auto _lk = scoped_lock_t{get_registration_mutex()};

    ROCP_INFO << __FUNCTION__;

    if(!get_clients()) return false;

    for(auto& itr : *get_clients())
    {
        invoke_client_initializer(itr);
    }

    return true;
}

bool
invoke_client_finalizers()
{
    // NOTE: this function is expected to only be invoked from the finalize function (which sets the
    // fini status)

    if(get_init_status() < 1 || get_fini_status() > 0) return false;

    if(get_clients())
    {
        for(auto& itr : *get_clients())
        {
            if(itr) invoke_client_finalizer(itr->internal_client_id);
        }
    }

    return true;
}

std::vector<std::optional<client_library>*>
get_retained_attachment_clients()
{
    auto attachment_clients = std::vector<std::optional<client_library>*>{};
    if(!get_clients()) return attachment_clients;

    for(auto& client : *get_clients())
    {
        if(!client || client->role != client_role::attachment) continue;
        attachment_clients.emplace_back(&client);
    }
    return attachment_clients;
}

void
stop_attachment_session(std::optional<client_library>& client, bool invoke_tool_detach)
{
    context::stop_client_contexts(client->internal_client_id);

    hsa::async_copy_sync();
    hsa::queue_controller_sync();
    // Client detach frees callback and buffer machinery next, so no
    // callback-capable signal-less completion may survive.
    kfd::signal_less_fence_completions();
    pc_sampling::service_sync(client->internal_client_id);

    if(invoke_tool_detach && client->configure_attach_result &&
       client->configure_attach_result->tool_detach)
    {
        auto _fini_status = get_fini_status();
        if(_fini_status == 0) set_fini_status(-1);
        client->configure_attach_result->tool_detach(client->configure_attach_result->tool_data);
        if(_fini_status == 0) set_fini_status(_fini_status);
    }

    context::deactivate_client_contexts(client->internal_client_id);
}

rocprofiler_status_t
invoke_client_attaches()
{
    ROCP_INFO << "Starting retained attachment clients. # of registered clients: "
              << get_num_clients();

    auto clients = get_retained_attachment_clients();
    if(clients.empty())
    {
        ROCP_INFO << "No retained attachment clients are available";
        return ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE;
    }

    auto* attach_state = get_attach_status();
    if(attach_state == nullptr) return ROCPROFILER_STATUS_ERROR_FINALIZED;
    if(attach_state->session_active.load(std::memory_order_acquire))
        return ROCPROFILER_STATUS_ERROR_CONTEXT_CONFLICT;

    auto started_clients = std::vector<std::optional<client_library>*>{};
    for(auto* client : clients)
    {
        auto& retained_client = client->value();
        auto  contexts        = context::get_client_contexts(retained_client.internal_client_id);
        for(auto context_id : contexts)
            code_object::replay_context(context::get_registered_context(context_id));

        if(retained_client.configure_attach_result &&
           retained_client.configure_attach_result->tool_attach)
        {
            ROCP_INFO << fmt::format("Client {} is attaching... Number of contexts: {}",
                                     retained_client.name,
                                     contexts.size());

            auto status = retained_client.configure_attach_result->tool_attach(
                nullptr,
                contexts.data(),
                contexts.size(),
                retained_client.configure_attach_result->tool_data);

            if(status != 0)
            {
                stop_attachment_session(*client, true);
                for(auto itr = started_clients.rbegin(); itr != started_clients.rend(); ++itr)
                    stop_attachment_session(**itr, true);
                return ROCPROFILER_STATUS_ERROR;
            }
        }
        else
        {
            ROCP_INFO << "Client " << retained_client.name
                      << " does not have tool_attach; starting its contexts in the SDK";
            for(auto context_id : contexts)
            {
                if(context::get_active_context(context_id) != nullptr) continue;
                auto status = context::start_context(context_id);
                if(status != ROCPROFILER_STATUS_SUCCESS)
                {
                    stop_attachment_session(*client, false);
                    for(auto itr = started_clients.rbegin(); itr != started_clients.rend(); ++itr)
                        stop_attachment_session(**itr, true);
                    return status;
                }
            }
        }
        started_clients.emplace_back(client);
    }

    attach_state->session_active.store(true, std::memory_order_release);

    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
invoke_client_detaches()
{
    ROCP_INFO << "Stopping retained attachment clients. # of registered clients: "
              << get_num_clients();

    auto clients = get_retained_attachment_clients();
    if(clients.empty())
    {
        ROCP_INFO << "No retained attachment clients are available";
        return ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE;
    }

    auto* attach_state = get_attach_status();
    if(attach_state == nullptr) return ROCPROFILER_STATUS_ERROR_FINALIZED;
    if(!attach_state->session_active.load(std::memory_order_acquire))
        return ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE;

    for(auto itr = clients.rbegin(); itr != clients.rend(); ++itr)
    {
        auto&      retained_client = (*itr)->value();
        const auto has_tool_detach = (retained_client.configure_attach_result &&
                                      retained_client.configure_attach_result->tool_detach);
        const auto client_name     = retained_client.name;
        stop_attachment_session(**itr, true);
        if(!has_tool_detach)
            ROCP_INFO << "Client " << client_name
                      << " does not have tool_detach; its contexts were stopped by the SDK";
    }

    attach_state->session_active.store(false, std::memory_order_release);

    return ROCPROFILER_STATUS_SUCCESS;
}

void
invoke_client_finalizer(rocprofiler_client_id_t client_id)
{
    ROCP_INFO << __FUNCTION__ << "(client_id=" << client_id.handle << ")";

    auto _lk = scoped_lock_t{get_registration_mutex()};

    if(!get_clients()) return;

    for(auto& itr : *get_clients())
    {
        if(itr && itr->internal_client_id.handle == client_id.handle &&
           itr->mutable_client_id.handle == client_id.handle)
        {
            context::stop_client_contexts(itr->internal_client_id);
            if(itr->configure_result && itr->configure_result->finalize)
            {
                ROCP_INFO << fmt::format("invoking tool finalize for {} :: {} :: {} :: {} :: {}",
                                         itr->get_name(),
                                         sdk::utility::as_hex(itr->configure_func),
                                         sdk::utility::as_hex(itr->configure_result),
                                         sdk::utility::as_hex(itr->configure_result->initialize),
                                         sdk::utility::as_hex(itr->configure_result->finalize));

                // set to nullptr so finalize only gets called once
                rocprofiler_tool_finalize_t _finalize_func = nullptr;
                std::swap(_finalize_func, itr->configure_result->finalize);

                hsa::async_copy_sync();
                hsa::queue_controller_sync();
                // Terminal fail-closed fence: the client finalizer frees the
                // tool's callback/buffer machinery next, so no callback-capable
                // signal-less completion may survive. On timeout abandon+disable
                // process-wide. No-op with the feature off.
                kfd::signal_less_fence_completions();
                pc_sampling::service_sync(itr->internal_client_id);

                auto _fini_status = get_fini_status();
                if(_fini_status == 0) set_fini_status(-1);
                _finalize_func(itr->configure_result->tool_data);
                if(_fini_status == 0) set_fini_status(_fini_status);
            }
            context::deactivate_client_contexts(itr->internal_client_id);
            itr.reset();
        }
    }
}
}  // namespace

bool
is_initializing_attachment_client()
{
    return get_initializing_attachment_client();
}

bool
is_attachment_session_active()
{
    auto* attach_state = get_attach_status();
    return (attach_state) ? attach_state->session_active.load(std::memory_order_acquire) : false;
}

bool
uses_rocattach_hsa_interception()
{
    auto* attach_state = get_attach_status();
    return (attach_state) ? (attach_state->table_available.load(std::memory_order_acquire) &&
                             attach_state->hsa_interception_active.load(std::memory_order_acquire))
                          : false;
}

void
init_logging()
{
    common::init_logging("ROCPROFILER");
}

// ensure that logging is always initialized when library is loaded
bool init_logging_at_load = (init_logging(), true);

uint32_t
get_client_offset()
{
    static uint32_t _v = []() {
        auto gen = std::mt19937{std::random_device{}()};
        auto rng = std::uniform_int_distribution<uint32_t>{
            std::numeric_limits<uint8_t>::max(),
            std::numeric_limits<uint32_t>::max() - std::numeric_limits<uint8_t>::max()};
        return rng(gen);
    }();
    return _v;
}

int
get_init_status()
{
    return (get_status()) ? get_status()->first.load(std::memory_order_acquire) : 1;
}

int
get_fini_status()
{
    return (get_status()) ? get_status()->second.load(std::memory_order_acquire) : 1;
}

void
set_init_status(int v)
{
    if(get_status()) get_status()->first.store(v, std::memory_order_release);
}

void
set_fini_status(int v)
{
    if(get_status()) get_status()->second.store(v, std::memory_order_release);
}

void
client_initialize(std::optional<client_library>& client)
{
    set_init_status(-1);
    invoke_client_configure(client);
    invoke_client_initializer(client);
    if(get_num_clients() > 0) internal_threading::initialize();
    // initialization is no longer available
    set_init_status(1);
}

rocprofiler_status_t
load_attachment_client(const char* tool_path)
{
    init_logging();

    if(tool_path == nullptr || std::string_view{tool_path}.empty())
        return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;
    if(get_fini_status() != 0) return ROCPROFILER_STATUS_ERROR_FINALIZED;
    if(get_attach_status() == nullptr) return ROCPROFILER_STATUS_ERROR_FINALIZED;
    if(get_init_status() < 0)
    {
        // A startup initialization on another thread uses initialize()'s call_once.
        // Joining it here closes the race between listener readiness and first attach.
        initialize();
        if(get_init_status() < 0) return ROCPROFILER_STATUS_ERROR_CONFIGURATION_LOCKED;
    }

    auto* handle = dlopen(tool_path, RTLD_LOCAL | RTLD_LAZY);
    if(handle == nullptr)
    {
        ROCP_ERROR << fmt::format("Failed to load attachment tool '{}': {}", tool_path, dlerror());
        return ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE;
    }

    auto configure_func                = rocprofiler_configure_func_t{};
    auto configure_attach_func         = rocprofiler_configure_attach_func_t{};
    *(void**) (&configure_func)        = dlsym(handle, "rocprofiler_configure");
    *(void**) (&configure_attach_func) = dlsym(handle, "rocprofiler_configure_attach");

    auto symbol_belongs_to_library = [handle](const void* symbol) {
        auto* loaded_object = static_cast<link_map*>(nullptr);
        auto  symbol_info   = Dl_info{};
        if(symbol == nullptr || dlinfo(handle, RTLD_DI_LINKMAP, &loaded_object) != 0 ||
           loaded_object == nullptr || loaded_object->l_name == nullptr ||
           std::string_view{loaded_object->l_name}.empty() || dladdr(symbol, &symbol_info) == 0 ||
           symbol_info.dli_fname == nullptr)
            return false;

        if(reinterpret_cast<uintptr_t>(symbol_info.dli_fbase) ==
           static_cast<uintptr_t>(loaded_object->l_addr))
            return true;

        return same_library_path(fs::path{loaded_object->l_name}, fs::path{symbol_info.dli_fname});
    };

    if(!symbol_belongs_to_library(reinterpret_cast<const void*>(configure_func)))
    {
        ROCP_ERROR << fmt::format("Attachment tool '{}' must directly define rocprofiler_configure",
                                  tool_path);
        dlclose(handle);
        return ROCPROFILER_STATUS_ERROR_INCOMPATIBLE_ABI;
    }
    if(configure_attach_func != nullptr &&
       !symbol_belongs_to_library(reinterpret_cast<const void*>(configure_attach_func)))
    {
        ROCP_INFO << fmt::format(
            "Ignoring rocprofiler_configure_attach resolved through a dependency of '{}'",
            tool_path);
        configure_attach_func = nullptr;
    }

    auto initialize_all_clients = false;
    {
        auto _lk         = scoped_lock_t{get_registration_mutex()};
        auto init_status = get_init_status();
        if(init_status < 0)
        {
            dlclose(handle);
            return ROCPROFILER_STATUS_ERROR_CONFIGURATION_LOCKED;
        }
        initialize_all_clients = (init_status == 0);

        auto* clients           = get_clients();
        auto  client_registered = false;
        for(auto& itr : *clients)
        {
            if(!itr) continue;

            if(itr->role == client_role::attachment)
            {
                auto same_client = (itr->configure_func == configure_func &&
                                    itr->configure_attach_func == configure_attach_func);
                if(same_client)
                {
                    dlclose(handle);
                    client_registered = true;
                    break;
                }
                continue;
            }

            if(itr->configure_func == configure_func)
            {
                if(initialize_all_clients)
                {
                    itr->name                  = tool_path;
                    itr->role                  = client_role::attachment;
                    itr->configure_attach_func = configure_attach_func;
                    if(itr->dlhandle == nullptr)
                        itr->dlhandle = handle;
                    else
                        dlclose(handle);
                    client_registered = true;
                    break;
                }

                ROCP_ERROR << fmt::format(
                    "Attachment tool '{}' is already registered as a non-attachment "
                    "client; attaching the same tool instance is not supported",
                    tool_path);
                dlclose(handle);
                return ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE;
            }
        }

        if(!client_registered)
        {
            auto& client = emplace_client(*clients,
                                          tool_path,
                                          handle,
                                          configure_func,
                                          configure_attach_func,
                                          client_role::attachment);
            if(!initialize_all_clients) client_initialize(client);
        }
    }

    if(initialize_all_clients) initialize();

    auto attachment_client_ready = false;
    {
        auto _lk = scoped_lock_t{get_registration_mutex()};
        for(auto& itr : *get_clients())
        {
            if(itr && itr->role == client_role::attachment && itr->configure_func == configure_func)
            {
                attachment_client_ready = (itr->configure_result != nullptr);
                if(!attachment_client_ready)
                {
                    // A configure function may register process-lifetime callbacks before
                    // returning nullptr. Retain the client and its DSO so those callbacks never
                    // point into an unloaded library, but remove it from the attachment lifecycle.
                    itr->role = client_role::declined_attachment;
                    internal_threading::deregister_client_callbacks(itr->internal_client_id.handle);
                }
                break;
            }
        }
    }

    if(!attachment_client_ready)
    {
        ROCP_ERROR << fmt::format("Attachment tool '{}' declined configuration", tool_path);
        return ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE;
    }

    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
load_attachment_tool(const char* tool_paths)
{
    if(tool_paths == nullptr) return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;

    auto paths = sdk::parse::tokenize(std::string{tool_paths}, ":");
    if(paths.empty()) return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;

    for(const auto& path : paths)
    {
        auto status = load_attachment_client(path.c_str());
        if(status != ROCPROFILER_STATUS_SUCCESS) return status;
    }

    auto clients = get_retained_attachment_clients();
    if(clients.empty()) return ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE;

    // Initializers for generic tools may start contexts even without attach callbacks. Establish a
    // clean session boundary; per-context code-object replay happens immediately before
    // tool_attach.
    for(auto* client : clients)
    {
        auto client_id = client->value().internal_client_id;
        context::stop_client_contexts(client_id);
        context::deactivate_client_contexts(client_id);
    }

    auto* attach_state = get_attach_status();
    if(attach_state == nullptr) return ROCPROFILER_STATUS_ERROR_FINALIZED;
    attach_state->client_loaded.store(true, std::memory_order_release);
    return late::invoke_register_propagation();
}

void
initialize()
{
    init_logging();

    ROCP_INFO << "rocprofiler initialize called...";

    if(get_init_status() == 1) return;

    // A re-entrant call from the thread that is currently running the call_once
    // below must return instead of blocking: invoke_client_configures() dlopens
    // the tool library, whose constructor can call back into initialize(), and
    // std::call_once on an in-progress once_flag deadlocks the thread executing
    // it. Any *other* thread falls through and blocks until initialization
    // completes, rather than proceeding against a partially initialized SDK.
    static thread_local bool _initializing = false;
    if(_initializing)
    {
        ROCP_INFO << "rocprofiler initialize ignored (re-entrant call during "
                     "initialization)...";
        return;
    }

    static auto _once = std::once_flag{};
    std::call_once(_once, []() {
        auto _initializing_scope = common::scope_destructor{[]() { _initializing = false; },
                                                            []() { _initializing = true; }};

        ROCP_INFO << "rocprofiler initialize started...";
        // set the "ROCPROFILER_REGISTER_LIBRARY" env var
        set_rocprofiler_register_library();
        // initialization is in process
        set_init_status(-1);
        std::atexit([]() {
            finalize();
            common::destroy_static_tl_objects();
            common::destroy_static_objects();
        });
        invoke_client_configures();
        invoke_client_initializers();
        if(get_num_clients() > 0) internal_threading::initialize();
        // initialization is no longer available
        set_init_status(1);

        if(get_num_clients() > 0)
        {
            for(const auto& itr : *get_clients())
            {
                if(!itr) continue;
                size_t _client_registered_ctx = 0;
                for(const auto* citr : context::get_registered_contexts())
                {
                    if(citr->client_idx == itr->internal_client_id.handle) ++_client_registered_ctx;
                }

                size_t _client_activated_ctx = 0;
                for(const auto* citr : context::get_active_contexts())
                {
                    if(citr->client_idx == itr->internal_client_id.handle) ++_client_activated_ctx;
                }

                ROCP_INFO << fmt::format("rocprofiler-sdk client '{}' registered {} context(s) and "
                                         "started {} context(s)",
                                         (itr->mutable_client_id.name)
                                             ? std::string_view{itr->mutable_client_id.name}
                                             : std::string_view{"unspecified"},
                                         _client_registered_ctx,
                                         _client_activated_ctx);
            }
        }
    });
}

void
finalize()
{
#if defined(CODECOV) && CODECOV > 0
    if(get_fini_status() > 0) __gcov_dump();
#endif

    if(get_fini_status() > 0)
    {
        ROCP_INFO << "ignoring finalization request (value=" << get_fini_status() << ")";
        return;
    }

    static thread_local bool _finalizing = false;
    if(_finalizing)
    {
        ROCP_INFO << "ignoring re-entrant finalization request (value=" << get_fini_status() << ")";
        return;
    }

    ROCP_INFO << "finalizing rocprofiler (value=" << get_fini_status() << ")";

    static auto _once = std::once_flag{};
    std::call_once(_once, []() {
        auto finalizing_scope =
            common::scope_destructor{[]() { _finalizing = false; }, []() { _finalizing = true; }};
        auto num_clients = get_num_clients();
        set_fini_status(-1);

        // Signal-less teardown steps 1-6, in the one order that strands no EOP-proven
        // completion. Must precede the sequence below: queue_controller_fini stops the
        // completion monitor that runs these completions, and correlation_id_finalize
        // consults the loss ledger this populates. Its drain waits on the in-flight counter,
        // so it still works when an application hsa_shut_down stopped the monitor first.
        // No-op in a process that never brought the dispatch log up.
        kfd::signal_less_teardown();

        hsa::async_copy_fini();
        counters::device_counting_service_finalize();
        SPM::spm_device_counting_service_finalize();
        hsa::queue_controller_fini();
        thread_trace::finalize();
        ompt::finalize_ompt();
        kfd::finalize();
#if ROCPROFILER_SDK_HSA_PC_SAMPLING > 0
        // WARNING: this must precede `code_object::finalize()`
        pc_sampling::code_object::finalize();
        // WARNING: this must follows queue_controller_fini.
        pc_sampling::service_fini();
#endif
        code_object::finalize();
        context::correlation_id_finalize();
        if(get_init_status() > 0)
        {
            invoke_client_finalizers();
        }
        if(num_clients > 0) internal_threading::finalize();
        set_fini_status(1);
    });

#if defined(CODECOV) && CODECOV > 0
    __gcov_dump();
#endif
}

rocprofiler_status_t
attach()
{
    if(get_clients() && get_tool_library_load_failed())
    {
        ROCP_ERROR << "attach failed because a ROCP_TOOL_LIBRARIES library could not be loaded "
                      "when this process first configured rocprofiler-sdk. Restart the process "
                      "to retry";
        return ROCPROFILER_STATUS_ERROR;
    }

    return invoke_client_attaches();
}

rocprofiler_status_t
detach()
{
    return invoke_client_detaches();
}
}  // namespace registration
}  // namespace rocprofiler

extern "C" {
rocprofiler_status_t
rocprofiler_is_initialized(int* status)
{
    *status = rocprofiler::registration::get_init_status();
    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
rocprofiler_is_finalized(int* status)
{
    *status = rocprofiler::registration::get_fini_status();
    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
rocprofiler_force_configure(rocprofiler_configure_func_t configure_func)
{
    using scoped_lock_t = rocprofiler::registration::scoped_lock_t;

    rocprofiler::registration::init_logging();

    if(rocprofiler::registration::get_fini_status() != 0) return ROCPROFILER_STATUS_ERROR_FINALIZED;

    ROCP_INFO << "forcing rocprofiler configuration";

    auto* forced_configs = rocprofiler::registration::get_forced_configures();

    struct forced_config_info
    {
        bool   exists             = false;
        size_t num_forced_configs = 0;
    };

    auto _forced_cfg_info = forced_config_info{};
    if(forced_configs)
    {
        auto _lk         = scoped_lock_t{rocprofiler::registration::get_registration_mutex()};
        _forced_cfg_info = forced_configs->wlock(
            [](auto& _forced_configures, auto _configure_func) {
                if(_forced_configures.find(_configure_func) != _forced_configures.end())
                {
                    ROCP_INFO << "ignoring duplicate forced configure";
                    return forced_config_info{true, _forced_configures.size()};
                }
                _forced_configures.emplace(_configure_func);
                return forced_config_info{false, _forced_configures.size()};
            },
            configure_func);
    }

    if(_forced_cfg_info.exists)
    {
        ROCP_INFO << "ignoring duplicate forced configure";
        return ROCPROFILER_STATUS_SUCCESS;
    }

    if(_forced_cfg_info.num_forced_configs > 1 || rocprofiler::registration::get_init_status() > 0)
    {
        ROCP_INFO << "adding forced configure";
        {
            auto  _lk     = scoped_lock_t{rocprofiler::registration::get_registration_mutex()};
            auto& _client = emplace_client(*rocprofiler::registration::get_clients(),
                                           "(forced...)",
                                           nullptr,
                                           configure_func,
                                           nullptr,
                                           rocprofiler::registration::client_role::forced);

            rocprofiler::registration::client_initialize(_client);
        }

        auto status = rocprofiler::registration::late::invoke_register_propagation();
        if(status != ROCPROFILER_STATUS_SUCCESS)
        {
            ROCP_CI_LOG(WARNING) << fmt::format("Failed to invoke rocprofiler-register propagation "
                                                "during anytime initialization :: {} :: {}",
                                                rocprofiler_get_status_name(status),
                                                rocprofiler_get_status_string(status));
        }

        return status;
    }

    // An already initialized SDK (init_status > 0) took the anytime-initialization
    // path above, so a non-zero status here means init_status < 0: initialization
    // is in progress and the configuration window is closed. init_status == 0 is
    // the normal first forced configure and falls through to the code below.
    if(auto _init_status = rocprofiler::registration::get_init_status(); _init_status != 0)
    {
        ROCP_WARNING << "rocprofiler_force_configure() ignored (CONFIGURATION_LOCKED): "
                        "rocprofiler-sdk initialization is already in progress (init_status="
                     << _init_status
                     << "). The configuration window is closed; this commonly occurs when the "
                        "OpenMP runtime started an OMPT tool that initialized rocprofiler-sdk "
                        "before the application called rocprofiler_force_configure().";
        return ROCPROFILER_STATUS_ERROR_CONFIGURATION_LOCKED;
    }

    // ROCPROFILER_REGISTER_FORCE_LOAD=1 forces rocprofiler-register to load rocprofiler-sdk
    rocprofiler::common::set_env("ROCPROFILER_REGISTER_FORCE_LOAD", "1", 1);
    // make sure this library is the one that rocprofiler-register uses
    rocprofiler::registration::set_rocprofiler_register_library();
    // full initialization
    rocprofiler::registration::initialize();

    // Trigger re-propagation of all registered API tables via rocprofiler-register.
    // This enables late-start profiling where runtimes may have already initialized
    // and registered their API tables before rocprofiler-sdk was loaded.
    auto status = rocprofiler::registration::late::invoke_register_propagation();
    if(status != ROCPROFILER_STATUS_SUCCESS)
    {
        ROCP_INFO << fmt::format(
            "Failed to invoke rocprofiler-register propagation. This is normal if runtimes have "
            "not initialized yet, or if rocprofiler-register is not loaded. Runtimes that "
            "initialize after this call will be automatically profiled :: {} :: {}",
            rocprofiler_get_status_name(status),
            rocprofiler_get_status_string(status));
    }

    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
rocprofiler_iterate_runtime_registration_info(rocprofiler_runtime_registration_info_cb_t callback,
                                              void*                                      data)
{
    auto registrations = ::rocprofiler::registration::iterate::get_runtime_registrations(nullptr);

    if(!registrations.has_value()) return ROCPROFILER_STATUS_ERROR_INCOMPATIBLE_REGISTER_VERSION;

    for(auto& itr : *registrations)
    {
        int ret = callback(&itr, data);
        if(ret != 0) break;
    }

    return ROCPROFILER_STATUS_SUCCESS;
}

int
rocprofiler_set_api_table(const char* name,
                          uint64_t    lib_version,
                          uint64_t    lib_instance,
                          void**      tables,
                          uint64_t    num_tables)
{
    // implementation has a call once
    rocprofiler::registration::init_logging();

    ROCP_INFO << __FUNCTION__ << "(\"" << name << "\", " << lib_version << ", " << lib_instance
              << ", ..., " << num_tables << ")";

    // if finalized/finalizing, ignore
    if(rocprofiler::registration::get_fini_status() != 0)
    {
        ROCP_WARNING << fmt::format(
            R"(rocprofiler-sdk has been finalized, ignoring {}(name="{}", lib_version={}, lib_instance={}, ..., num_tables={}) ...)",
            __FUNCTION__,
            name,
            lib_version,
            lib_instance,
            num_tables);
        return 0;
    }

    auto* attach_state = rocprofiler::registration::get_attach_status();
    if(attach_state == nullptr) return 0;

    const auto is_rocattach = (std::string_view{name} == "rocattach");
    if(is_rocattach)
    {
        // Record process-wide infrastructure availability before client initialization.
        attach_state->table_available.store(true, std::memory_order_release);
    }

    static auto _once = std::once_flag{};
    std::call_once(_once, rocprofiler::registration::initialize);

    // Verify that the rocattach table is always the first table registered when the attach
    // feature is in use. Any table registered before rocattach means modules may be initialized
    // without awareness of attachment.
    static auto _non_rocattach_registered = std::atomic<bool>{false};
    static auto _rocattach_registered     = std::atomic<bool>{false};
    if(is_rocattach)
    {
        auto first_rocattach = !_rocattach_registered.exchange(true);
        ROCP_CI_LOG_IF(WARNING, first_rocattach && _non_rocattach_registered.load())
            << "sdk-attach API table was not the first API table registered. The attach library "
               "must be registered before all other API tables for correctness of traced objects.";
    }
    else
    {
        _non_rocattach_registered.store(true);
    }

    // pass to ROCTx init
    ROCP_ERROR_IF(num_tables == 0) << "rocprofiler expected " << name
                                   << " library to pass at least one table, not " << num_tables;
    ROCP_ERROR_IF(tables == nullptr) << "rocprofiler expected pointer to array of tables from "
                                     << name << " library, not a nullptr";

    if(std::string_view{name} == "hip")
    {
        // pass to hip init
        ROCP_ERROR_IF(num_tables > 1) << "rocprofiler expected HIP library to pass 1 API table for "
                                      << name << ", not " << num_tables;

        auto* hip_runtime_api_table = static_cast<HipDispatchTable*>(*tables);

        // needed for anytime initialization. If this is the first time the dispatch table is passed
        // to rocprofiler-sdk, this is a no-op. If a tool late initializes after another tool has
        // already initialized, this restores the dispatch table to the original function pointers
        // so the ensuing modifications based one the new and existing contexts are made. In this
        // late initialization scenario, after this function runs, any function calls to this API
        // happening on a background thread will be lost. We expect this to be a very rare scenario
        // but the alternatives are quite complex or problematic: (A) we always instrument every
        // layer of the dispatch table even if there are no (current) tools requesting those
        // services, (B) we allow the layering to be in different orders, or (C) we have a very
        // complex system which maintains the consistent ordering of the layers but only does
        // restoration on the functions which are layered. Solution A has overhead implications,
        // especially at the HSA layer; Solution B has unknown side-effects and cannot be adequately
        // tested due to the sheer number of possible permutations; and Solution C has complexity
        // and maintainability implications. Given the expected rarity of late initialization while
        // another tool is active and making API calls on a background thread, we chose to accept
        // the potential loss of some API calls.
        rocprofiler::hip::restore_table(hip_runtime_api_table, lib_instance);

        // store a reference of the HipDispatchTable implementations for invoking these
        // functions without going through tracing wrappers
        rocprofiler::hip::copy_table(hip_runtime_api_table, lib_instance);

        rocprofiler::hip::graph::update_table(hip_runtime_api_table);
        rocprofiler::hip::event::update_table(hip_runtime_api_table);

        // install rocprofiler API wrappers
        rocprofiler::hip::update_table(hip_runtime_api_table, lib_instance);

        // Tracing notifications the runtime has initialized
        rocprofiler::runtime_init::initialize(
            ROCPROFILER_RUNTIME_INITIALIZATION_HIP, lib_version, lib_instance);

        // install HIP stream deduction wrappers
        rocprofiler::hip::stream::update_table(hip_runtime_api_table);

        // allow tools to install API wrappers
        rocprofiler::intercept_table::notify_intercept_table_registration(
            ROCPROFILER_HIP_RUNTIME_TABLE,
            lib_version,
            lib_instance,
            std::make_tuple(hip_runtime_api_table));
    }
    else if(std::string_view{name} == "hip_compiler")
    {
        // pass to hip init
        ROCP_ERROR_IF(num_tables > 1) << "rocprofiler expected HIP library to pass 1 API table for "
                                      << name << ", not " << num_tables;

        auto* hip_compiler_api_table = static_cast<HipCompilerDispatchTable*>(*tables);

        // needed for anytime initialization. If this is the first time the dispatch table is passed
        // to rocprofiler-sdk, this is a no-op. If a tool late initializes after another tool has
        // already initialized, this restores the dispatch table to the original function pointers
        // so the ensuing modifications based one the new and existing contexts are made. In this
        // late initialization scenario, after this function runs, any function calls to this API
        // happening on a background thread will be lost. We expect this to be a very rare scenario
        // but the alternatives are quite complex or problematic: (A) we always instrument every
        // layer of the dispatch table even if there are no (current) tools requesting those
        // services, (B) we allow the layering to be in different orders, or (C) we have a very
        // complex system which maintains the consistent ordering of the layers but only does
        // restoration on the functions which are layered. Solution A has overhead implications,
        // especially at the HSA layer; Solution B has unknown side-effects and cannot be adequately
        // tested due to the sheer number of possible permutations; and Solution C has complexity
        // and maintainability implications. Given the expected rarity of late initialization while
        // another tool is active and making API calls on a background thread, we chose to accept
        // the potential loss of some API calls.
        rocprofiler::hip::restore_table(hip_compiler_api_table, lib_instance);

        // store a reference of the HipCompilerDispatchTable implementations for invoking these
        // functions without going through tracing wrappers
        rocprofiler::hip::copy_table(hip_compiler_api_table, lib_instance);

        rocprofiler::code_object::initialize(hip_compiler_api_table);

        // install rocprofiler API wrappers
        rocprofiler::hip::update_table(hip_compiler_api_table, lib_instance);

        // allow tools to install API wrappers
        rocprofiler::intercept_table::notify_intercept_table_registration(
            ROCPROFILER_HIP_COMPILER_TABLE,
            lib_version,
            lib_instance,
            std::make_tuple(hip_compiler_api_table));
    }
    else if(std::string_view{name} == "hsa")
    {
        // this is a slight hack due to a hsa-runtime bug with rocprofiler-register which
        // causes it to register the API table twice when HSA_TOOL_LIB is set to this
        // rocprofiler library. Fixed in Gerrit review 961592.
        setenv("HSA_TOOLS_ROCPROFILER_V1_TOOLS", "0", 0);

        // pass to hsa init
        ROCP_ERROR_IF(num_tables > 1)
            << "rocprofiler expected HSA library to pass 1 API table, not " << num_tables;

        auto* hsa_api_table = static_cast<HsaApiTable*>(*tables);

#if ROCPROFILER_SDK_HSA_PC_SAMPLING > 0
        auto hsa_api_table_size = hsa_api_table->version.minor_id;
        auto runtime_pc_sampling_table =
            (offsetof(::HsaApiTable, pc_sampling_ext_) < hsa_api_table_size);
#endif

        // needed for anytime initialization. If this is the first time the dispatch table is passed
        // to rocprofiler-sdk, this is a no-op. If a tool late initializes after another tool has
        // already initialized, this restores the dispatch table to the original function pointers
        // so the ensuing modifications based one the new and existing contexts are made. In this
        // late initialization scenario, after this function runs, any function calls to this API
        // happening on a background thread will be lost. We expect this to be a very rare scenario
        // but the alternatives are quite complex or problematic: (A) we always instrument every
        // layer of the dispatch table even if there are no (current) tools requesting those
        // services, (B) we allow the layering to be in different orders, or (C) we have a very
        // complex system which maintains the consistent ordering of the layers but only does
        // restoration on the functions which are layered. Solution A has overhead implications,
        // especially at the HSA layer; Solution B has unknown side-effects and cannot be adequately
        // tested due to the sheer number of possible permutations; and Solution C has complexity
        // and maintainability implications. Given the expected rarity of late initialization while
        // another tool is active and making API calls on a background thread, we chose to accept
        // the potential loss of some API calls.
        rocprofiler::hsa::restore_table(hsa_api_table->core_, lib_instance);
        rocprofiler::hsa::restore_table(hsa_api_table->amd_ext_, lib_instance);
        rocprofiler::hsa::restore_table(hsa_api_table->image_ext_, lib_instance);
        rocprofiler::hsa::restore_table(hsa_api_table->finalizer_ext_, lib_instance);
        rocprofiler::hsa::restore_table(hsa_api_table->tools_, lib_instance);
#if ROCPROFILER_SDK_HSA_PC_SAMPLING > 0
        if(runtime_pc_sampling_table)
            rocprofiler::hsa::restore_table(hsa_api_table->pc_sampling_ext_, lib_instance);
#endif

        auto* attach_api = rocprofiler::registration::get_attach_api_table();
        auto  hsa_interception_active =
            (attach_api != nullptr && rocprofiler_attach_table_owns_hsa_interception(attach_api));
        if(attach_api != nullptr && !hsa_interception_active)
        {
            // Attachment-enabled processes publish the rocattach table before HSA. Ensure its
            // hooks are active on this first HSA registration, before any application queue can be
            // created. The attach library makes this initialization idempotent.
            hsa_interception_active = (rocprofiler_attach_table_initialize_hsa_interception(
                                           attach_api, hsa_api_table) == 0);
        }
        attach_state->hsa_interception_active.store(hsa_interception_active,
                                                    std::memory_order_release);

        // store a reference of the HsaApiTable implementations for invoking these functions
        // without going through tracing wrappers
        rocprofiler::hsa::copy_table(hsa_api_table->core_, lib_instance);
        rocprofiler::hsa::copy_table(hsa_api_table->amd_ext_, lib_instance);
        rocprofiler::hsa::copy_table(hsa_api_table->image_ext_, lib_instance);
        rocprofiler::hsa::copy_table(hsa_api_table->finalizer_ext_, lib_instance);
        rocprofiler::hsa::copy_table(hsa_api_table->tools_, lib_instance);
#if ROCPROFILER_SDK_HSA_PC_SAMPLING > 0
        if(runtime_pc_sampling_table)
            rocprofiler::hsa::copy_table(hsa_api_table->pc_sampling_ext_, lib_instance);
#endif

        // Enable before profiling resources take clock samples. ROCr keeps this mode enabled
        // for the process lifetime; API-only tools do not need the additional sampling.
        if(!rocprofiler::context::get_registered_contexts(
                rocprofiler::hsa::needs_high_precision_timestamps)
                .empty())
            rocprofiler::hsa::enable_high_precision_timestamps(hsa_api_table->amd_ext_);

        rocprofiler::aqlprofile::hsa_rsrc_factory_init(hsa_api_table);

        // need to construct agent mappings before initializing the queue controller
        rocprofiler::agent::construct_agent_cache(hsa_api_table);
        // An exception must not cross the ROCr C ABI, but a thread-trace failure must not
        // prevent the rest of the profiler from initializing either.
        try
        {
            rocprofiler::thread_trace::initialize(hsa_api_table);
        } catch(const std::exception& e)
        {
            ROCP_ERROR << "Unable to initialize thread-trace resources: " << e.what();
        }
        // code_object::initialize must precede queue_controller_init: when the attach library is
        // in use, queue interception is live immediately upon queue_controller_init returning, so
        // any dispatch that arrives before code object hooks are installed would miss load
        // notifications. The same ordering is required here (non-attach path) so that the HSA
        // table hook state is consistent before queue processing can begin.
        rocprofiler::code_object::initialize(hsa_api_table);
        rocprofiler::hsa::queue_controller_init(hsa_api_table);
        // Process agent ctx's that were started prior to HSA init
        rocprofiler::counters::device_counting_service_hsa_registration();
        rocprofiler::SPM::spm_device_counting_service_hsa_registration();

        rocprofiler::hsa::async_copy_init(hsa_api_table, lib_instance);
        rocprofiler::hsa::memory_allocation_init(hsa_api_table->core_, lib_instance);
        rocprofiler::hsa::memory_allocation_init(hsa_api_table->amd_ext_, lib_instance);
        rocprofiler::kernel_replay::memory_tracker_init(hsa_api_table->core_, lib_instance);
        rocprofiler::kernel_replay::memory_tracker_init(hsa_api_table->amd_ext_, lib_instance);
#if ROCPROFILER_SDK_HSA_PC_SAMPLING > 0
        if(runtime_pc_sampling_table)
            rocprofiler::pc_sampling::code_object::initialize(hsa_api_table);
#endif
        rocprofiler::thread_trace::code_object::initialize(hsa_api_table);

        // install rocprofiler API wrappers
        rocprofiler::hsa::update_table(hsa_api_table->core_, lib_instance);
        rocprofiler::hsa::update_table(hsa_api_table->amd_ext_, lib_instance);
        rocprofiler::hsa::update_table(hsa_api_table->image_ext_, lib_instance);
        rocprofiler::hsa::update_table(hsa_api_table->finalizer_ext_, lib_instance);
        rocprofiler::hsa::update_table(hsa_api_table->tools_, lib_instance);

        // install queue interposition AFTER update_table so our wrappers
        // sit outermost in core_ and chain through the tracing functors
        {
            auto non_queue_interposition_contexts = rocprofiler::context::get_registered_contexts(
                [](const rocprofiler::context::context* ctx) {
                    return (ctx->dispatch_counter_collection != nullptr ||
                            ctx->dispatch_thread_trace != nullptr || ctx->pc_sampler != nullptr ||
                            ctx->dispatch_spm != nullptr ||
                            ctx->is_tracing(ROCPROFILER_BUFFER_TRACING_HIP_GRAPH) ||
                            ctx->is_tracing(ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY) ||
                            ctx->is_tracing(ROCPROFILER_CALLBACK_TRACING_HIP_EVENT) ||
                            ctx->is_tracing(ROCPROFILER_BUFFER_TRACING_HIP_EVENT) ||
                            (ctx->device_thread_trace != nullptr &&
                             ctx->device_thread_trace->requires_queue_intercept()));
                });
            auto device_thread_trace_contexts = rocprofiler::context::get_registered_contexts(
                [](const rocprofiler::context::context* ctx) {
                    return ctx->device_thread_trace != nullptr;
                });
            auto registered_contexts = rocprofiler::context::get_registered_contexts();

            ROCP_INFO << fmt::format(
                "[queue-interposition] {} registered contexts, {} of them non-inline. The presence "
                "of any non-inline context will prevent inline intercept (for the time being).",
                registered_contexts.size(),
                non_queue_interposition_contexts.size());

            // if non_queue_interposition_contexts is empty, default to inline intercept.
            // if non_queue_interposition_contexts is not empty, default to non-inline intercept.
            auto enable_queue_interposition = rocprofiler::common::get_env(
                "ROCPROFILER_QUEUE_INTERPOSITION", non_queue_interposition_contexts.empty());

            // With no registered context there is nothing to intercept for. Installing the inline
            // path starts the completion monitor and its record emitter, and the SDK creates no
            // internal threads when no tool is active. This overrides the environment variable.
            if(registered_contexts.empty()) enable_queue_interposition = false;

            if(enable_queue_interposition && !device_thread_trace_contexts.empty() &&
               !rocprofiler::hsa::enable_queue_intercept())
                enable_queue_interposition = false;

            // if ROCPROFILER_QUEUE_INTERPOSITION is explicitly set to true, but there are contexts
            // that require non-inline intercept, print a warning and fall back to non-inline
            // intercept
            if(enable_queue_interposition && !non_queue_interposition_contexts.empty())
            {
                ROCP_WARNING << fmt::format(
                    "ROCPROFILER_QUEUE_INTERPOSITION was explicitly set to true, but {} contexts "
                    "were found that require non-inline intercept. Falling back to non-inline "
                    "intercept...",
                    non_queue_interposition_contexts.size());
                enable_queue_interposition = false;
            }

            // report the final decision on inline vs non-inline intercept
            ROCP_INFO << "[queue-interposition] ROCPROFILER_QUEUE_INTERPOSITION="
                      << (enable_queue_interposition ? "true" : "false");

            // (eventually) we will want to always install the intercepts so that dynamic enablement
            // of inline intercept can occur when conditions allow.
            if(enable_queue_interposition)
                rocprofiler::hsa::queue_interposition::interposition_init(
                    hsa_api_table->core_, enable_queue_interposition);
        }

        // Replay device thread trace contexts started before hsa_init(). Must run
        // after queue_controller_init + interposition; starting SQTT earlier hangs the GPU.
        rocprofiler::thread_trace::start_active_contexts();

#if ROCPROFILER_SDK_HSA_PC_SAMPLING > 0
        // Initialize PC sampling service if configured
        if(runtime_pc_sampling_table)
            rocprofiler::pc_sampling::post_hsa_init_start_active_service();
#endif

        // Tracing notifications the runtime has initialized
        rocprofiler::runtime_init::initialize(
            ROCPROFILER_RUNTIME_INITIALIZATION_HSA, lib_version, lib_instance);

        // allow tools to install API wrappers
        rocprofiler::intercept_table::notify_intercept_table_registration(
            ROCPROFILER_HSA_TABLE, lib_version, lib_instance, std::make_tuple(hsa_api_table));
    }
    else if(std::string_view{name} == "roctx")
    {
        // pass to ROCTx init
        ROCP_FATAL_IF(num_tables < 3)
            << "rocprofiler expected ROCTX library to pass 3 API tables, not " << num_tables;
        ROCP_ERROR_IF(num_tables > 3)
            << "rocprofiler expected ROCTX library to pass 3 API tables, not " << num_tables;

        auto* roctx_core = static_cast<roctxCoreApiTable_t*>(tables[0]);
        auto* roctx_ctrl = static_cast<roctxControlApiTable_t*>(tables[1]);
        auto* roctx_name = static_cast<roctxNameApiTable_t*>(tables[2]);

        // needed for anytime initialization. If this is the first time the dispatch table is passed
        // to rocprofiler-sdk, this is a no-op. If a tool late initializes after another tool has
        // already initialized, this restores the dispatch table to the original function pointers
        // so the ensuing modifications based one the new and existing contexts are made. In this
        // late initialization scenario, after this function runs, any function calls to this API
        // happening on a background thread will be lost. We expect this to be a very rare scenario
        // but the alternatives are quite complex or problematic: (A) we always instrument every
        // layer of the dispatch table even if there are no (current) tools requesting those
        // services, (B) we allow the layering to be in different orders, or (C) we have a very
        // complex system which maintains the consistent ordering of the layers but only does
        // restoration on the functions which are layered. Solution A has overhead implications,
        // especially at the HSA layer; Solution B has unknown side-effects and cannot be adequately
        // tested due to the sheer number of possible permutations; and Solution C has complexity
        // and maintainability implications. Given the expected rarity of late initialization while
        // another tool is active and making API calls on a background thread, we chose to accept
        // the potential loss of some API calls.
        rocprofiler::marker::restore_table(roctx_core, lib_instance);
        rocprofiler::marker::restore_table(roctx_ctrl, lib_instance);
        rocprofiler::marker::restore_table(roctx_name, lib_instance);

        // any internal modifications to the roctxApiTable_t need to be done before we make
        // the copy or else those modifications will be lost when ROCTx tracing is enabled because
        // the ROCTx tracing invokes the function pointers from the copy below
        rocprofiler::marker::copy_table(roctx_core, lib_instance);
        rocprofiler::marker::copy_table(roctx_ctrl, lib_instance);
        rocprofiler::marker::copy_table(roctx_name, lib_instance);

        // install rocprofiler API wrappers
        rocprofiler::marker::update_table(roctx_core);
        rocprofiler::marker::update_table(roctx_ctrl);
        rocprofiler::marker::update_table(roctx_name);

        rocprofiler::marker::range::update_table(roctx_core, lib_instance);

        // Tracing notifications the runtime has initialized
        rocprofiler::runtime_init::initialize(
            ROCPROFILER_RUNTIME_INITIALIZATION_MARKER, lib_version, lib_instance);

        // allow tools to install API wrappers
        rocprofiler::intercept_table::notify_intercept_table_registration(
            ROCPROFILER_MARKER_CORE_TABLE, lib_version, lib_instance, std::make_tuple(roctx_core));

        rocprofiler::intercept_table::notify_intercept_table_registration(
            ROCPROFILER_MARKER_CONTROL_TABLE,
            lib_version,
            lib_instance,
            std::make_tuple(roctx_ctrl));

        rocprofiler::intercept_table::notify_intercept_table_registration(
            ROCPROFILER_MARKER_NAME_TABLE, lib_version, lib_instance, std::make_tuple(roctx_name));
    }
    else if(std::string_view{name} == "rccl")
    {
        // pass to rccl init
        ROCP_ERROR_IF(num_tables > 1)
            << "rocprofiler expected RCCL library to pass 1 API table, not " << num_tables;

        auto* rccl_api = static_cast<rcclApiFuncTable*>(tables[0]);

        auto is_valid_rccl_dispatch_table = (rccl_api != nullptr);

        // Runtime ABI validation for RCCL API dispatch table.
        //
        // NOTE: These checks are necessary because rocprofiler-sdk enforces ABI
        // compatibility at compile time. If RCCL is rebuilt afterwards with an
        // incorrect or mismatched dispatch table, compile-time checks are bypassed.
#if ROCPROFILER_SDK_COMPUTE_VERSION(RCCL_API_TRACE_VERSION_MAJOR,                                  \
                                    0,                                                             \
                                    RCCL_API_TRACE_VERSION_PATCH) >= 1
        // 1. For RCCL_API_TRACE_VERSION_PATCH = 1, ncclAllReduceWithBias_fn is expected
        //    to be the last entry (38th function) in the dispatch table. Its offset is
        //    therefore used as the canonical end of the table for patch 1.
        //
        //    Problem: Some intermediate RCCL commits introduced new APIs *before*
        //    ncclAllReduceWithBias_fn without bumping the ABI patch version. That
        //    breaks the ABI contract with rocprofiler-sdk, because the table layout no
        //    longer matches what the SDK was compiled against.
        //
        // 2. This check prevents such mismatches at runtime:
        //    a. NCCL_VERSION_CODE < 22703 → indicates the first RCCL build was taken
        //       before the broken commits.
        //    b. rccl_api->size > offsetof(..., ncclAllReduceWithBias_fn) + sizeof(void*)
        //       → indicates the current RCCL dispatch table is larger than expected,
        //       meaning newer (broken) entries were inserted before the known last API.
        //
        //    If both conditions are true, the dispatch table is invalid and tracing is
        //    disabled to avoid corrupt output.
        if(is_valid_rccl_dispatch_table && NCCL_VERSION_CODE < 22703 &&
           rccl_api->size > offsetof(rcclApiFuncTable, ncclAllReduceWithBias_fn) + sizeof(void*))
        {
            is_valid_rccl_dispatch_table = false;

            ROCP_CI_LOG(WARNING) << fmt::format(
                "Invalid RCCL dispatch table: layout does not match the expected "
                "rocprofiler-SDK ABI (RCCL API Trace v{}.{}.{}). "
                "Tracing is disabled to prevent corrupted data. "
                "Use a compatible RCCL version.",
                RCCL_API_TRACE_VERSION_MAJOR,
                0,
                RCCL_API_TRACE_VERSION_PATCH);
        }
#endif
        if(is_valid_rccl_dispatch_table)
        {
            // needed for anytime initialization. If this is the first time the dispatch table is
            // passed to rocprofiler-sdk, this is a no-op. If a tool late initializes after another
            // tool has already initialized, this restores the dispatch table to the original
            // function pointers so the ensuing modifications based one the new and existing
            // contexts are made. In this late initialization scenario, after this function runs,
            // any function calls to this API happening on a background thread will be lost. We
            // expect this to be a very rare scenario but the alternatives are quite complex or
            // problematic: (A) we always instrument every layer of the dispatch table even if there
            // are no (current) tools requesting those services, (B) we allow the layering to be in
            // different orders, or (C) we have a very complex system which maintains the consistent
            // ordering of the layers but only does restoration on the functions which are layered.
            // Solution A has overhead implications, especially at the HSA layer; Solution B has
            // unknown side-effects and cannot be adequately tested due to the sheer number of
            // possible permutations; and Solution C has complexity and maintainability
            // implications. Given the expected rarity of late initialization while another tool is
            // active and making API calls on a background thread, we chose to accept the potential
            // loss of some API calls.
            rocprofiler::rccl::restore_table(rccl_api, lib_instance);

            // any internal modifications to the rcclApiFuncTable need to be done before we make
            // the copy or else those modifications will be lost when RCCL API tracing is
            // enabled because the RCCL API tracing invokes the function pointers from the copy
            // below
            rocprofiler::rccl::copy_table(rccl_api, lib_instance);

            // install rocprofiler API wrappers
            rocprofiler::rccl::update_table(rccl_api);

            // Tracing notifications the runtime has initialized
            rocprofiler::runtime_init::initialize(
                ROCPROFILER_RUNTIME_INITIALIZATION_RCCL, lib_version, lib_instance);

            // allow tools to install API wrappers
            rocprofiler::intercept_table::notify_intercept_table_registration(
                ROCPROFILER_RCCL_TABLE, lib_version, lib_instance, std::make_tuple(rccl_api));
        }
        else
        {
            ROCP_CI_LOG(WARNING) << "RCCL API tracing is disabled: dispatch table is invalid.";
        }
    }
    else if(std::string_view{name} == "rocdecode")
    {
        // pass to rocdecode init
        ROCP_ERROR_IF(num_tables > 1)
            << "rocprofiler expected ROCDecode library to pass 1 API table, not " << num_tables;

        auto* rocdecode_api = static_cast<RocDecodeDispatchTable*>(tables[0]);

        // needed for anytime initialization. If this is the first time the dispatch table is
        // passed to rocprofiler-sdk, this is a no-op. If a tool late initializes after another
        // tool has already initialized, this restores the dispatch table to the original
        // function pointers so the ensuing modifications based one the new and existing
        // contexts are made. In this late initialization scenario, after this function runs,
        // any function calls to this API happening on a background thread will be lost. We
        // expect this to be a very rare scenario but the alternatives are quite complex or
        // problematic: (A) we always instrument every layer of the dispatch table even if there
        // are no (current) tools requesting those services, (B) we allow the layering to be in
        // different orders, or (C) we have a very complex system which maintains the consistent
        // ordering of the layers but only does restoration on the functions which are layered.
        // Solution A has overhead implications, especially at the HSA layer; Solution B has
        // unknown side-effects and cannot be adequately tested due to the sheer number of
        // possible permutations; and Solution C has complexity and maintainability
        // implications. Given the expected rarity of late initialization while another tool is
        // active and making API calls on a background thread, we chose to accept the potential
        // loss of some API calls.
        rocprofiler::rocdecode::restore_table(rocdecode_api, lib_instance);

        // any internal modifications to the rocdecodeApiFuncTable need to be done before we make
        // the copy or else those modifications will be lost when ROCDecode API tracing is enabled
        // because the ROCDecode API tracing invokes the function pointers from the copy below
        rocprofiler::rocdecode::copy_table(rocdecode_api, lib_instance);

        // install rocprofiler API wrappers
        rocprofiler::rocdecode::update_table(rocdecode_api);

        // Tracing notifications the runtime has initialized
        rocprofiler::runtime_init::initialize(
            ROCPROFILER_RUNTIME_INITIALIZATION_ROCDECODE, lib_version, lib_instance);

        // allow tools to install API wrappers
        rocprofiler::intercept_table::notify_intercept_table_registration(
            ROCPROFILER_ROCDECODE_TABLE, lib_version, lib_instance, std::make_tuple(rocdecode_api));
    }
    else if(std::string_view{name} == "rocjpeg")
    {
        ROCP_ERROR_IF(num_tables > 1)
            << "rocprofiler expected rocJPEG library to pass 1 API table, not " << num_tables;

        auto* rocjpeg_api = static_cast<RocJpegDispatchTable*>(tables[0]);

        // needed for anytime initialization. If this is the first time the dispatch table is
        // passed to rocprofiler-sdk, this is a no-op. If a tool late initializes after another
        // tool has already initialized, this restores the dispatch table to the original
        // function pointers so the ensuing modifications based one the new and existing
        // contexts are made. In this late initialization scenario, after this function runs,
        // any function calls to this API happening on a background thread will be lost. We
        // expect this to be a very rare scenario but the alternatives are quite complex or
        // problematic: (A) we always instrument every layer of the dispatch table even if there
        // are no (current) tools requesting those services, (B) we allow the layering to be in
        // different orders, or (C) we have a very complex system which maintains the consistent
        // ordering of the layers but only does restoration on the functions which are layered.
        // Solution A has overhead implications, especially at the HSA layer; Solution B has
        // unknown side-effects and cannot be adequately tested due to the sheer number of
        // possible permutations; and Solution C has complexity and maintainability
        // implications. Given the expected rarity of late initialization while another tool is
        // active and making API calls on a background thread, we chose to accept the potential
        // loss of some API calls.
        rocprofiler::rocjpeg::restore_table(rocjpeg_api, lib_instance);

        // any internal modifications to the rocjpegApiFuncTable need to be done before we make
        // the copy or else those modifications will be lost when rocJPEG API tracing is enabled
        // because the rocJPEG API tracing invokes the function pointers from the copy below
        rocprofiler::rocjpeg::copy_table(rocjpeg_api, lib_instance);

        // install rocprofiler API wrappers
        rocprofiler::rocjpeg::update_table(rocjpeg_api);

        // Tracing notifications the runtime has initialized
        rocprofiler::runtime_init::initialize(
            ROCPROFILER_RUNTIME_INITIALIZATION_ROCJPEG, lib_version, lib_instance);

        // allow tools to install API wrappers
        rocprofiler::intercept_table::notify_intercept_table_registration(
            ROCPROFILER_ROCJPEG_TABLE, lib_version, lib_instance, std::make_tuple(rocjpeg_api));
    }
    else if(std::string_view{name} == "rocshmem")
    {
        ROCP_ERROR_IF(num_tables > 1)
            << "rocprofiler expected rocSHMEM library to pass 1 API table, not " << num_tables;

        auto* rocshmem_api = static_cast<rocshmemApiFuncTable*>(tables[0]);

        // needed for anytime initialization. If this is the first time the dispatch table is
        // passed to rocprofiler-sdk, this is a no-op. If a tool late initializes after another
        // tool has already initialized, this restores the dispatch table to the original
        // function pointers so the ensuing modifications based one the new and existing
        // contexts are made. In this late initialization scenario, after this function runs,
        // any function calls to this API happening on a background thread will be lost. We
        // expect this to be a very rare scenario but the alternatives are quite complex or
        // problematic: (A) we always instrument every layer of the dispatch table even if there
        // are no (current) tools requesting those services, (B) we allow the layering to be in
        // different orders, or (C) we have a very complex system which maintains the consistent
        // ordering of the layers but only does restoration on the functions which are layered.
        // Solution A has overhead implications, especially at the HSA layer; Solution B has
        // unknown side-effects and cannot be adequately tested due to the sheer number of
        // possible permutations; and Solution C has complexity and maintainability
        // implications. Given the expected rarity of late initialization while another tool is
        // active and making API calls on a background thread, we chose to accept the potential
        // loss of some API calls.
        rocprofiler::rocshmem::restore_table(rocshmem_api, lib_instance);

        // any internal modifications to the rocshmemApiFuncTable need to be done before we make
        // the copy or else those modifications will be lost when rocSHMEM API tracing is enabled
        // because the rocSHMEM API tracing invokes the function pointers from the copy below
        rocprofiler::rocshmem::copy_table(rocshmem_api, lib_instance);

        // install rocprofiler API wrappers
        rocprofiler::rocshmem::update_table(rocshmem_api);

        // Tracing notifications the runtime has initialized
        rocprofiler::runtime_init::initialize(
            ROCPROFILER_RUNTIME_INITIALIZATION_ROCSHMEM, lib_version, lib_instance);

        // allow tools to install API wrappers
        rocprofiler::intercept_table::notify_intercept_table_registration(
            ROCPROFILER_ROCSHMEM_TABLE, lib_version, lib_instance, std::make_tuple(rocshmem_api));
    }
    else if(std::string_view{name} == "hipFile")
    {
        ROCP_ERROR_IF(num_tables > 1)
            << "rocprofiler expected hipFILE library to pass 1 API table, not " << num_tables;

        auto* hipfile_api = static_cast<hipFileDispatchTable*>(tables[0]);

        // needed for anytime initialization. If this is the first time the dispatch table is
        // passed to rocprofiler-sdk, this is a no-op. If a tool late initializes after another
        // tool has already initialized, this restores the dispatch table to the original
        // function pointers so the ensuing modifications based one the new and existing
        // contexts are made. In this late initialization scenario, after this function runs,
        // any function calls to this API happening on a background thread will be lost. We
        // expect this to be a very rare scenario but the alternatives are quite complex or
        // problematic: (A) we always instrument every layer of the dispatch table even if there
        // are no (current) tools requesting those services, (B) we allow the layering to be in
        // different orders, or (C) we have a very complex system which maintains the consistent
        // ordering of the layers but only does restoration on the functions which are layered.
        // Solution A has overhead implications, especially at the HSA layer; Solution B has
        // unknown side-effects and cannot be adequately tested due to the sheer number of
        // possible permutations; and Solution C has complexity and maintainability
        // implications. Given the expected rarity of late initialization while another tool is
        // active and making API calls on a background thread, we chose to accept the potential
        // loss of some API calls.
        rocprofiler::hipfile::restore_table(hipfile_api, lib_instance);

        // Save the original table before installing wrappers; wrappers call through the copy.
        rocprofiler::hipfile::copy_table(hipfile_api, lib_instance);

        // install rocprofiler API wrappers
        rocprofiler::hipfile::update_table(hipfile_api);

        // Tracing notifications the runtime has initialized
        rocprofiler::runtime_init::initialize(
            ROCPROFILER_RUNTIME_INITIALIZATION_HIPFILE, lib_version, lib_instance);

        // allow tools to install API wrappers
        rocprofiler::intercept_table::notify_intercept_table_registration(
            ROCPROFILER_HIPFILE_TABLE, lib_version, lib_instance, std::make_tuple(hipfile_api));
    }
    else if(is_rocattach)
    {
        ROCP_ERROR_IF(num_tables > 1)
            << "rocprofiler expected rocprofiler attach library to pass 1 API table, not "
            << num_tables;

        auto* rocattach_api = static_cast<RocAttachDispatchTable*>(tables[0]);
        rocprofiler::registration::get_attach_api_table() = rocattach_api;
        attach_state->hsa_interception_active.store(
            rocprofiler_attach_table_owns_hsa_interception(rocattach_api),
            std::memory_order_release);

        // Unlike other APIs, we do not offer tracing for our own attach library. Integrate its
        // queue and code-object registries immediately so startup clients consume the same proxy
        // queues that a later attachment client will adopt.
        rocprofiler::code_object::initialize(rocattach_api);
        rocprofiler::hsa::queue_controller_init(rocattach_api);
#if ROCPROFILER_SDK_HSA_PC_SAMPLING > 0
        rocprofiler::pc_sampling::code_object::initialize(rocattach_api);
#endif
        rocprofiler::thread_trace::code_object::initialize(rocattach_api);
    }
    else
    {
        return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;
    }

    (void) lib_version;
    (void) lib_instance;
    (void) tables;
    (void) num_tables;

    return 0;
}
}
