// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#define TIMEMORY_KOKKOSP_POSTFIX ROCPROFSYS_PUBLIC_API

#include "library/kokkosp.hpp"
#include <cstdint>

#include "api.hpp"
#include "common/clocks.hpp"
#include "common/defines.h"
#include "common/env_vars.hpp"
#include "common/path.hpp"
#include "core/agent.hpp"
#include "core/agent_manager.hpp"
#include "core/components/fwd.hpp"
#include "core/config.hpp"
#include "core/node_info.hpp"
#include "core/setting_value.hpp"
#include "core/trace_cache/cache_manager.hpp"
#include "core/trace_cache/cacheable.hpp"
#include "core/trace_cache/sample_type.hpp"
#include "library/components/category_region.hpp"
#include "library/runtime.hpp"

#include <timemory/api/kokkosp.hpp>
#include <timemory/components/macros.hpp>
#include <timemory/hash/types.hpp>
#include <timemory/manager/manager.hpp>
#include <timemory/mpl/concepts.hpp>
#include <timemory/mpl/type_traits.hpp>
#include <timemory/mpl/types.hpp>
#include <timemory/process/process.hpp>
#include <timemory/settings/settings.hpp>
#include <timemory/storage/definition.hpp>  // IWYU pragma: keep
#include <timemory/utility/procfs/maps.hpp>
#include <timemory/utility/types.hpp>
#include <timemory/variadic/auto_tuple.hpp>
#include <timemory/variadic/definition.hpp>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "logger/debug.hpp"

#include <atomic>
#include <cstdlib>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace kokkosp  = ::tim::kokkosp;
namespace category = ::tim::category;
namespace comp     = ::rocprofsys::component;

using kokkosp_region = comp::local_category_region<category::kokkos>;

//--------------------------------------------------------------------------------------//

namespace tim
{
template <>
inline auto
invoke_preinit<kokkosp::memory_tracker>(long)
{
    kokkosp::memory_tracker::label()       = "kokkos_memory";
    kokkosp::memory_tracker::description() = "Kokkos Memory tracker";
}
}  // namespace tim

//--------------------------------------------------------------------------------------//

namespace
{
std::string kokkos_banner =
    "#---------------------------------------------------------------------------#";

//--------------------------------------------------------------------------------------//

inline void
setup_kernel_logger()
{
    if((tim::settings::debug() && tim::settings::verbose() >= 3) ||
       rocprofsys::config::get_use_kokkosp_kernel_logger())
    {
        kokkosp::logger_t::get_initializer() = [](kokkosp::logger_t& _obj) {
            _obj.initialize<kokkosp::kernel_logger>();
        };
    }
}

}  // namespace

namespace
{
bool                     _standalone_initialized = false;
bool                     _kp_deep_copy           = false;
size_t                   _name_len_limit         = 0;
std::string              _kp_prefix              = {};
std::vector<std::string> _initialize_arguments   = {};

template <typename Tp>
void
set_invalid_id(Tp* _v)
{
    constexpr bool is32 = std::is_same<Tp, std::uint32_t>::value;
    constexpr bool is64 = std::is_same<Tp, std::uint64_t>::value;
    static_assert(is32 || is64, "only support std::uint32_t or std::uint64_t");

    *_v = std::numeric_limits<Tp>::max();
}

template <typename Tp>
bool
is_invalid_id(Tp _v)
{
    constexpr bool is32 = std::is_same<Tp, std::uint32_t>::value;
    constexpr bool is64 = std::is_same<Tp, std::uint64_t>::value;
    static_assert(is32 || is64, "only support std::uint32_t or std::uint64_t");

    return (_v == std::numeric_limits<Tp>::max());
}

template <typename Tp>
auto
strlength(Tp&& _v)
{
    using type = ::tim::concepts::unqualified_type_t<Tp>;
    if constexpr(std::is_same<type, std::string_view>::value ||
                 std::is_same<type, std::string>::value)
    {
        return _v.length();
    }
    else
    {
        return strnlen(_v, std::max<size_t>(_name_len_limit, 1));
    }
}

template <typename Arg, typename... Args>
bool
violates_name_rules(Arg&& _arg, Args&&... _args)
{
    // for causal profiling we only consider callbacks which are explicitly named
    if(rocprofsys::config::get_use_causal() &&
       (std::string_view{ _arg }.starts_with("Kokkos::") ||
        std::string_view{ _arg }.find("Space::") != std::string_view::npos))
    {
        return true;
    }

    const size_t _len =
        (strlength(std::forward<Arg>(_arg)) + ... + strlength(std::forward<Args>(_args)));

    // ignore labels without names
    if(_len == 0)
    {
        return true;
    }
    if(_name_len_limit == 0)
    {
        return false;
    }

    return (_len >= _name_len_limit);
}
}  // namespace

namespace
{
// Kokkos events are host-side; they are attributed to the first CPU agent.
constexpr std::uint32_t k_kokkos_cpu_index = 0;

void
metadata_initialize_kokkos_category()
{
    rocprofsys::trace_cache::get_metadata_registry().add_string(
        rocprofsys::trait::name<category::kokkos>::value);
}

void
metadata_initialize_kokkos_track()
{
    constexpr const char* k_name = rocprofsys::trait::name<category::kokkos>::value;

    auto& registry = rocprofsys::trace_cache::get_metadata_registry();
    registry.ensure_track(k_name, std::nullopt);
    registry.add_pmc_info(
        { .type             = rocprofsys::agent_type::cpu,
          .agent_type_index = k_kokkos_cpu_index,
          .target_arch      = "CPU",
          .event_code       = 0,
          .instance_id      = 0,
          .name             = k_name,
          .symbol           = k_name,
          .description      = "Kokkos event",
          .long_description = "",
          .component        = "",
          .units            = "",
          .value_type       = std::string{ rocprofsys::trace_cache::k_absolute },
          .block            = "",
          .expression       = "",
          .is_constant      = 0,
          .is_derived       = 0,
          .extdata          = "{}" });
}

void
cache_kokkos_event(const char* name, const char* event_type, const char* target,
                   std::uint64_t timestamp_ns)
{
    nlohmann::json event_metadata;

    event_metadata["name"]       = name;
    event_metadata["event_type"] = event_type;
    event_metadata["target"]     = target;

    const size_t stack_id        = 0;
    const size_t parent_stack_id = 0;
    const size_t correlation_id  = 0;
    const char*  call_stack      = "{}";
    const char*  line_info       = "{}";

    rocprofsys::trace_cache::get_buffer_storage().store(
        rocprofsys::trace_cache::in_time_sample{
            static_cast<size_t>(rocprofsys::category_enum_id<category::kokkos>::value),
            rocprofsys::trait::name<category::kokkos>::value, timestamp_ns,
            event_metadata.dump(), stack_id, parent_stack_id, correlation_id, call_stack,
            line_info, k_kokkos_cpu_index });
}

}  // namespace
//--------------------------------------------------------------------------------------//

namespace rocprofsys::kokkosp
{
namespace
{

std::atomic<bool> _paused = false;

bool
is_paused()
{
    return _paused.load(std::memory_order_relaxed);
}

}  // namespace

void
pause()
{
    _paused.store(true, std::memory_order_relaxed);
}
void
resume()
{
    _paused.store(false, std::memory_order_relaxed);
}

}  // namespace rocprofsys::kokkosp

extern "C"
{
    struct Kokkos_Tools_ToolSettings
    {
        bool requires_global_fencing;
        bool padding[255];
    };

    void kokkosp_request_tool_settings(const std::uint32_t,
                                       Kokkos_Tools_ToolSettings*) ROCPROFSYS_PUBLIC_API;
    void kokkosp_dual_view_sync(const char*, const void* const,
                                bool) ROCPROFSYS_PUBLIC_API;
    void kokkosp_dual_view_modify(const char*, const void* const,
                                  bool) ROCPROFSYS_PUBLIC_API;

    void kokkosp_print_help(char*) {}

    void kokkosp_parse_args(int argc, char** argv)
    {
        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        if(!rocprofsys::config::settings_are_configured() &&
           rocprofsys::state::process::get() < rocprofsys::state::process::Active)
        {
            _standalone_initialized = true;

            LOG_DEBUG("Parsing arguments...");
            std::string _command_line = {};
            for(int i = 0; i < argc; ++i)
            {
                _initialize_arguments.emplace_back(argv[i]);
                _command_line.append(" ").append(argv[i]);
            }
            if(_command_line.length() > 1)
            {
                _command_line = _command_line.substr(1);
            }
            rocprofsys::set_env(rocprofsys::env_vars::COMMAND_LINE, _command_line, 0);
        }
    }

    void kokkosp_declare_metadata(const char* key, const char* value)
    {
        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        tim::manager::add_metadata(key, value);
    }

    void kokkosp_request_tool_settings(const std::uint32_t        _version,
                                       Kokkos_Tools_ToolSettings* _settings)
    {
        if(_version > 0)
        {
            _settings->requires_global_fencing = false;
        }
    }

    void kokkosp_init_library(const int loadSeq, const std::uint64_t interfaceVer,
                              [[maybe_unused]] const std::uint32_t devInfoCount,
                              [[maybe_unused]] void*               deviceInfo)
    {
        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);

        LOG_DEBUG(
            "Initializing rocprof-sys kokkos connector (sequence {}, version: {})...",
            loadSeq, interfaceVer);

        if(_standalone_initialized ||
           (!rocprofsys::config::settings_are_configured() &&
            rocprofsys::state::process::get() < rocprofsys::state::process::Active))
        {
            auto const _kokkos_profile_lib =
                rocprofsys::get_env<std::string>("KOKKOS_TOOLS_LIBS");
            if(_kokkos_profile_lib.find("librocprof-sys.so") != std::string::npos)
            {
                auto _maps = tim::procfs::read_maps(tim::process::get_id());
                auto _libs = std::set<std::string>{};
                for(auto& itr : _maps)
                {
                    auto&& _path = itr.pathname;
                    if(!_path.empty() && _path.at(0) != '[' &&
                       rocprofsys::path::is_regular_file(_path))
                    {
                        _libs.emplace(_path);
                    }
                }
                for(const auto& itr : _libs)
                {
                    if(itr.find("librocprof-sys-dl.so") != std::string::npos)
                    {
                        std::stringstream _libs_str{};
                        for(const auto& litr : _libs)
                        {
                            _libs_str << "- " << litr << "\n";
                        }
                        LOG_CRITICAL(
                            "{} was invoked with librocprof-sys.so as the "
                            "KOKKOS_TOOLS_LIBS."
                            "However, librocprof-sys-dl.so has already been loaded by "
                            "the process. To avoid duplicate collections culminating "
                            "is an error, please set KOKKOS_TOOLS_LIBS={}.Loaded "
                            "libraries: {}",
                            __FUNCTION__, itr, _libs_str.str());
                        ::rocprofsys::state::process::set(
                            ::rocprofsys::state::process::Finalized);
                        std::abort();
                    }
                }
            }

            LOG_DEBUG("Initializing rocprof-sys (standalone)... ");
            auto const _mode =
                rocprofsys::get_env<std::string>(rocprofsys::env_vars::MODE, "trace");
            auto const _arg0 = _initialize_arguments.empty()
                                   ? std::string{ "unknown" }
                                   : _initialize_arguments.at(0);

            _standalone_initialized = true;
            rocprofsys_set_mpi_hidden(false);
            rocprofsys_init_hidden(_mode.c_str(), false, _arg0.c_str());
            rocprofsys_push_trace_hidden("kokkos_main");

            metadata_initialize_kokkos_category();
            metadata_initialize_kokkos_track();
        }

        setup_kernel_logger();

        tim::trait::runtime_enabled<kokkosp::memory_tracker>::set(
            rocprofsys::config::get_use_timemory());

        LOG_DEBUG("Done");

        _name_len_limit =
            rocprofsys::config::get_setting_value<std::int64_t>(
                std::string{ rocprofsys::env_vars::KOKKOSP_NAME_LENGTH_MAX })
                .value_or(_name_len_limit);
        _kp_prefix = rocprofsys::config::get_setting_value<std::string>(
                         std::string{ rocprofsys::env_vars::KOKKOSP_PREFIX })
                         .value_or(_kp_prefix);

        _kp_deep_copy = rocprofsys::config::get_setting_value<bool>(
                            std::string{ rocprofsys::env_vars::KOKKOSP_DEEP_COPY })
                            .value_or(_kp_deep_copy);
    }

    void kokkosp_finalize_library()
    {
        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        if(_standalone_initialized)
        {
            rocprofsys_pop_trace_hidden("kokkos_main");
            LOG_DEBUG("Finalizing kokkos rocprof-sys connector (standalone)...");
            rocprofsys_finalize_hidden();
        }
        else
        {
            LOG_DEBUG("Finalizing kokkos rocprof-sys connector... ");
            kokkosp::cleanup();
        }
    }

    //----------------------------------------------------------------------------------//

    void kokkosp_begin_parallel_for(const char* name, std::uint32_t devid,
                                    std::uint64_t* kernid)
    {
        if(rocprofsys::kokkosp::is_paused())
        {
            return set_invalid_id(kernid);
        }
        if(violates_name_rules(name))
        {
            return set_invalid_id(kernid);
        }

        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        auto const pname =
            (devid > std::numeric_limits<std::uint16_t>::max())  // junk device number
                ? fmt::format("{} {} [for]", _kp_prefix, name)
                : fmt::format("{} {} [for][dev{}]", _kp_prefix, name, devid);
        *kernid = kokkosp::get_unique_id();
        kokkosp::logger_t{}.mark(1, __FUNCTION__, name, *kernid);
        kokkosp::create_profiler<kokkosp_region>(pname, *kernid);
        kokkosp::start_profiler<kokkosp_region>(*kernid);
    }

    void kokkosp_end_parallel_for(std::uint64_t kernid)
    {
        if(is_invalid_id(kernid))
        {
            return;
        }

        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        kokkosp::logger_t{}.mark(-1, __FUNCTION__, kernid);
        kokkosp::stop_profiler<kokkosp_region>(kernid);
        kokkosp::destroy_profiler<kokkosp_region>(kernid);
    }

    //----------------------------------------------------------------------------------//

    void kokkosp_begin_parallel_reduce(const char* name, std::uint32_t devid,
                                       std::uint64_t* kernid)
    {
        if(rocprofsys::kokkosp::is_paused())
        {
            return set_invalid_id(kernid);
        }
        if(violates_name_rules(name))
        {
            return set_invalid_id(kernid);
        }

        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        auto const pname =
            (devid > std::numeric_limits<std::uint16_t>::max())  // junk device number
                ? fmt::format("{} {} [reduce]", _kp_prefix, name)
                : fmt::format("{} {} [reduce][dev{}]", _kp_prefix, name, devid);
        *kernid = kokkosp::get_unique_id();
        kokkosp::logger_t{}.mark(1, __FUNCTION__, name, *kernid);
        kokkosp::create_profiler<kokkosp_region>(pname, *kernid);
        kokkosp::start_profiler<kokkosp_region>(*kernid);
    }

    void kokkosp_end_parallel_reduce(std::uint64_t kernid)
    {
        if(is_invalid_id(kernid))
        {
            return;
        }

        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        kokkosp::logger_t{}.mark(-1, __FUNCTION__, kernid);
        kokkosp::stop_profiler<kokkosp_region>(kernid);
        kokkosp::destroy_profiler<kokkosp_region>(kernid);
    }

    //----------------------------------------------------------------------------------//

    void kokkosp_begin_parallel_scan(const char* name, std::uint32_t devid,
                                     std::uint64_t* kernid)
    {
        if(rocprofsys::kokkosp::is_paused())
        {
            return set_invalid_id(kernid);
        }
        if(violates_name_rules(name))
        {
            return set_invalid_id(kernid);
        }

        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        auto const pname =
            (devid > std::numeric_limits<std::uint16_t>::max())  // junk device number
                ? fmt::format("{} {} [scan]", _kp_prefix, name)
                : fmt::format("{} {} [scan][dev{}]", _kp_prefix, name, devid);
        *kernid = kokkosp::get_unique_id();
        kokkosp::logger_t{}.mark(1, __FUNCTION__, name, *kernid);
        kokkosp::create_profiler<kokkosp_region>(pname, *kernid);
        kokkosp::start_profiler<kokkosp_region>(*kernid);
    }

    void kokkosp_end_parallel_scan(std::uint64_t kernid)
    {
        if(is_invalid_id(kernid))
        {
            return;
        }

        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        kokkosp::logger_t{}.mark(-1, __FUNCTION__, kernid);
        kokkosp::stop_profiler<kokkosp_region>(kernid);
        kokkosp::destroy_profiler<kokkosp_region>(kernid);
    }

    //----------------------------------------------------------------------------------//

    void kokkosp_begin_fence(const char* name, std::uint32_t devid, std::uint64_t* kernid)
    {
        if(rocprofsys::kokkosp::is_paused())
        {
            return set_invalid_id(kernid);
        }
        if(violates_name_rules(name))
        {
            return set_invalid_id(kernid);
        }

        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        auto const pname =
            (devid > std::numeric_limits<std::uint16_t>::max())  // junk device number
                ? fmt::format("{} {} [fence]", _kp_prefix, name)
                : fmt::format("{} {} [fence][dev{}]", _kp_prefix, name, devid);
        *kernid = kokkosp::get_unique_id();
        kokkosp::logger_t{}.mark(1, __FUNCTION__, name, *kernid);
        kokkosp::create_profiler<kokkosp_region>(pname, *kernid);
        kokkosp::start_profiler<kokkosp_region>(*kernid);
    }

    void kokkosp_end_fence(std::uint64_t kernid)
    {
        if(is_invalid_id(kernid))
        {
            return;
        }

        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        kokkosp::logger_t{}.mark(-1, __FUNCTION__, kernid);
        kokkosp::stop_profiler<kokkosp_region>(kernid);
        kokkosp::destroy_profiler<kokkosp_region>(kernid);
    }

    //----------------------------------------------------------------------------------//

    void kokkosp_push_profile_region(const char* name)
    {
        if(rocprofsys::kokkosp::is_paused())
        {
            return;
        }
        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        kokkosp::logger_t{}.mark(1, __FUNCTION__, name);
        kokkosp::get_profiler_stack<kokkosp_region>()
            .emplace_back(kokkosp::profiler_t<kokkosp_region>(name))
            .start();
    }

    void kokkosp_pop_profile_region()
    {
        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        kokkosp::logger_t{}.mark(-1, __FUNCTION__);
        if(kokkosp::get_profiler_stack<kokkosp_region>().empty())
        {
            return;
        }
        kokkosp::get_profiler_stack<kokkosp_region>().back().stop();
        kokkosp::get_profiler_stack<kokkosp_region>().pop_back();
    }

    //----------------------------------------------------------------------------------//

    void kokkosp_create_profile_section(const char* name, std::uint32_t* secid)
    {
        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        *secid           = kokkosp::get_unique_id();
        auto const pname = std::string{ name };
        kokkosp::create_profiler<kokkosp_region>(name, *secid);
    }

    void kokkosp_destroy_profile_section(std::uint32_t secid)
    {
        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        kokkosp::destroy_profiler<kokkosp_region>(secid);
    }

    //----------------------------------------------------------------------------------//

    void kokkosp_start_profile_section(std::uint32_t secid)
    {
        if(rocprofsys::kokkosp::is_paused())
        {
            return;
        }
        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        kokkosp::logger_t{}.mark(1, __FUNCTION__, secid);
        kokkosp::start_profiler<kokkosp_region>(secid);
    }

    void kokkosp_stop_profile_section(std::uint32_t secid)
    {
        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        kokkosp::logger_t{}.mark(-1, __FUNCTION__, secid);
        kokkosp::stop_profiler<kokkosp_region>(secid);
    }

    //----------------------------------------------------------------------------------//

    void kokkosp_allocate_data(const SpaceHandle space, const char* label,
                               const void* const ptr, const std::uint64_t size)
    {
        if(rocprofsys::kokkosp::is_paused())
        {
            return;
        }
        if(violates_name_rules(label))
        {
            return;
        }
        if(rocprofsys::config::get_use_causal())
        {
            return;
        }

        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        kokkosp::logger_t{}.mark(0, __FUNCTION__, space.name, label,
                                 fmt::format("[{}]", ptr), size);
        auto const pname =
            fmt::format("{} {} [allocate][{}]", _kp_prefix, label, space.name);
        kokkosp::profiler_alloc_t<>{ pname }.store(std::plus<std::int64_t>{}, size);
        kokkosp::profiler_t<kokkosp_region>{ pname }.mark();
    }

    void kokkosp_deallocate_data(const SpaceHandle space, const char* label,
                                 const void* const ptr, const std::uint64_t size)
    {
        if(rocprofsys::kokkosp::is_paused())
        {
            return;
        }
        if(violates_name_rules(label))
        {
            return;
        }
        if(rocprofsys::config::get_use_causal())
        {
            return;
        }

        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        kokkosp::logger_t{}.mark(0, __FUNCTION__, space.name, label,
                                 fmt::format("[{}]", ptr), size);
        auto const pname =
            fmt::format("{} {} [deallocate][{}]", _kp_prefix, label, space.name);
        kokkosp::profiler_alloc_t<>{ pname }.store(std::plus<std::int64_t>{}, size);
        kokkosp::profiler_t<kokkosp_region>{ pname }.mark();
    }

    //----------------------------------------------------------------------------------//

    void kokkosp_begin_deep_copy(SpaceHandle dst_handle, const char* dst_name,
                                 const void* dst_ptr, SpaceHandle src_handle,
                                 const char* src_name, const void* src_ptr,
                                 std::uint64_t size)
    {
        if(rocprofsys::kokkosp::is_paused())
        {
            return;
        }
        if(!_kp_deep_copy || rocprofsys::config::get_use_causal())
        {
            return;
        }
        if(violates_name_rules(dst_name, src_name))
        {
            return;
        }

        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        kokkosp::logger_t{}.mark(1, __FUNCTION__, dst_handle.name, dst_name,
                                 fmt::format("[{}]", dst_ptr), src_handle.name, src_name,
                                 fmt::format("[{}]", src_ptr), size);

        auto const name =
            fmt::format("{} {} [{}] <- {} [{}] [deep_copy]", _kp_prefix, dst_name,
                        dst_handle.name, src_name, src_handle.name);

        auto& _data = kokkosp::get_profiler_stack<kokkosp_region>();
        _data.emplace_back(name);
        _data.back().audit(dst_handle, dst_name, dst_ptr, src_handle, src_name, src_ptr,
                           size);
        _data.back().start();
        _data.back().store(tim::mpl::piecewise_select<kokkosp::memory_tracker>{},
                           std::plus<std::int64_t>{}, size);
    }

    void kokkosp_end_deep_copy()
    {
        if(!_kp_deep_copy || rocprofsys::config::get_use_causal())
        {
            return;
        }

        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        kokkosp::logger_t{}.mark(-1, __FUNCTION__);
        auto& _data = kokkosp::get_profiler_stack<kokkosp_region>();
        if(_data.empty())
        {
            return;
        }
        _data.back().store(tim::mpl::piecewise_select<kokkosp::memory_tracker>{},
                           std::minus<std::int64_t>{}, 0);
        _data.back().stop();
        _data.pop_back();
    }

    //----------------------------------------------------------------------------------//

    void kokkosp_profile_event(const char* name)
    {
        if(rocprofsys::kokkosp::is_paused())
        {
            return;
        }
        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        auto const _name = tim::get_hash_identifier_fast(tim::add_hash_id(name));
        kokkosp::profiler_t<kokkosp_region>{ _name }.mark();
    }

    //----------------------------------------------------------------------------------//

    void kokkosp_dual_view_sync(const char* label, const void* const, bool is_device)
    {
        if(rocprofsys::kokkosp::is_paused())
        {
            return;
        }
        if(violates_name_rules(label))
        {
            return;
        }

        auto const timestamp = rocprofsys::clocks::timeline::now_ns();

        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        if(rocprofsys::config::get_use_causal())
        {
            auto const _name = tim::get_hash_identifier_fast(
                tim::add_hash_id(fmt::format("{} {} [dual_view_sync][{}]", _kp_prefix,
                                             label, is_device ? "device" : "host")));
            kokkosp::profiler_t<kokkosp_region>{ _name }.mark();
        }

        cache_kokkos_event(fmt::format("{} {}", _kp_prefix, label).c_str(),
                           "[dual_view_sync]", is_device ? "device" : "host", timestamp);
    }

    void kokkosp_dual_view_modify(const char* label, const void* const, bool is_device)
    {
        if(rocprofsys::kokkosp::is_paused())
        {
            return;
        }
        if(violates_name_rules(label))
        {
            return;
        }

        auto const timestamp = rocprofsys::clocks::timeline::now_ns();
        auto const _thread_state_guard =
            rocprofsys::state::thread::scoped(rocprofsys::state::thread::Internal);
        if(rocprofsys::config::get_use_causal())
        {
            auto const _name = tim::get_hash_identifier_fast(
                tim::add_hash_id(fmt::format("{} {} [dual_view_modify][{}]", _kp_prefix,
                                             label, is_device ? "device" : "host")));
            kokkosp::profiler_t<kokkosp_region>{ _name }.mark();
        }

        cache_kokkos_event(fmt::format("{} {}", _kp_prefix, label).c_str(),
                           "[dual_view_modify]", is_device ? "device" : "host",
                           timestamp);
    }

    //----------------------------------------------------------------------------------//
}

TIMEMORY_INITIALIZE_STORAGE(kokkosp::memory_tracker)
