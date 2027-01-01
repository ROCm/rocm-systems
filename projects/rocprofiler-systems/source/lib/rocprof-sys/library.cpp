// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cstdint>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <timemory/log/color.hpp>
#include <timemory/tpls/cereal/cereal/cereal.hpp>
#include <vector>
//
//  above should always be included first
//
#include "api.hpp"
#include "backends/papi/types.hpp"
#include "backends/papi/wrapper.hpp"
#include "backends/posix/backend.hpp"
#include "backends/rocprofiler_sdk/backend.hpp"
#include "backends/rocprofiler_sdk/wrapper.hpp"
#include "common/clocks.hpp"
#include "common/defines.h"
#include "common/delimit.hpp"
#include "common/env_vars.hpp"
#include "common/path.hpp"
#include "common/setup.hpp"
#include "common/static_object.hpp"
#include "core/agent.hpp"
#include "core/agent_manager.hpp"
#include "core/categories.hpp"
#include "core/components/fwd.hpp"
#include "core/concepts.hpp"
#include "core/config.hpp"
#include "core/config/trace_period_config.hpp"
#include "core/control/session.hpp"
#include "core/control/triggers/time_window.hpp"
#include "core/control/waitable_clocks/posix.hpp"
#include "core/control/waitable_clocks/steady.hpp"
#include "core/cpu.hpp"
#include "core/gpu.hpp"
#include "core/library_checker.hpp"
#include "core/node_info.hpp"
#include "core/output/output_summary.hpp"
#include "core/process_environment_info.hpp"
#include "core/progress/bar.hpp"
#include "core/progress/callback.hpp"
#include "core/timemory.hpp"
#include "core/trace_cache/cache_manager.hpp"
#include "core/trace_cache/cacheable.hpp"
#include "core/trace_cache/metadata_registry.hpp"
#include "core/trace_cache/sample_type.hpp"
#include "core/utility.hpp"
#include "library/causal/components/causal_gotcha.hpp"
#include "library/causal/data.hpp"
#include "library/causal/experiment.hpp"
#include "library/causal/sampling.hpp"
#include "library/components/category_region.hpp"
#include "library/components/exit_gotcha.hpp"
#include "library/components/fork_gotcha.hpp"
#include "library/components/mpi_gotcha.hpp"
#include "library/components/mpip.hpp"
#include "library/components/numa_gotcha.hpp"
#include "library/components/pthread_gotcha.hpp"
#include "library/components/shmem_gotcha.hpp"
#include "library/components/shmem_gotcha_policy.hpp"
#include "library/components/ucx_gotcha.hpp"
#include "library/components/ucx_gotcha_policy.hpp"
#include "library/components/vaapi_gotcha.hpp"
#include "library/coverage.hpp"
#include "library/kokkosp.hpp"
#include "library/process_sampler.hpp"
#include "library/rocprofiler-sdk.hpp"
#include "library/runtime.hpp"
#include "library/sampling.hpp"
#include "library/thread_data.hpp"
#include "library/thread_info.hpp"
#include "library/tracing.hpp"
#include "services/callstack/lifecycle.hpp"
#include "services/papi_counter/papi_service.hpp"
#include "services/papi_counter/probe_interface.hpp"
#include "services/threads/thread_registry.hpp"

#include <timemory/hash/types.hpp>
#include <timemory/log/logger.hpp>
#include <timemory/manager/manager.hpp>
#include <timemory/mpl/type_traits.hpp>
#include <timemory/operations/types/file_output_message.hpp>
#include <timemory/process/process.hpp>
#include <timemory/process/threading.hpp>
#include <timemory/settings/types.hpp>
#include <timemory/signals/signal_handlers.hpp>
#include <timemory/signals/signal_mask.hpp>
#include <timemory/signals/types.hpp>
#include <timemory/utility/backtrace.hpp>
#include <timemory/utility/procfs/maps.hpp>

#include <rocprofiler-sdk/agent.h>
#include <rocprofiler-sdk/registration.h>

#include <nlohmann/json.hpp>

#include "logger/debug.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <pthread.h>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unistd.h>
#include <utility>

using namespace rocprofsys;

//======================================================================================//

namespace rocprofsys::timeout
{
void
setup() ROCPROFSYS_INTERNAL_API;
}

namespace
{
std::atomic<bool>  rocprofsys_init_library_done{ false };
std::atomic<pid_t> rocprofsys_init_tooling_done{ 0 };
std::atomic<bool>  rocprofsys_finalization_done{ false };
auto               _timemory_manager  = tim::manager::instance();
auto               _timemory_settings = tim::settings::shared_instance();

std::shared_ptr<control::session>&
get_control_session()
{
    static auto s_instance = std::make_shared<control::session>();
    return s_instance;
}

// The events that can be counted here; warns about every other one.
[[nodiscard]] std::vector<std::string>
countable_cpu_hw_events(const services::papi_counter::probe_interface& probe,
                        const std::vector<std::string>&                events)
{
    auto countable = probe.countable(events);
    for(auto const& event : events)
    {
        if(std::ranges::find(countable, event) == countable.end())
        {
            LOG_WARNING("CPU HW counter {} cannot be counted here, skipping it", event);
        }
    }
    return countable;
}

// What a user can expect from the legacy sampler but does not get from the new call-stack
// sampler.
void
log_callstack_sampler_limits()
{
    // Thread metrics are enabled by default, but this sampler does not collect them.
    // Tell the user how to get them.
    if(get_use_rocpd() &&
       categories_enable_thread_metrics(config::get_enabled_categories()))
    {
        LOG_INFO("Thread metrics (CPU time, peak memory, context switches, page faults) "
                 "are not collected. To collect them, set {}=ON",
                 env_vars::USE_LEGACY_CALLSTACK_SAMPLER);
    }
    if(!config::get_setting_value<std::string>(std::string{ env_vars::SAMPLING_TIDS })
            .value_or("")
            .empty())
    {
        LOG_WARNING("{} has no effect: all threads are sampled. To select threads, use "
                    "{}",
                    env_vars::SAMPLING_TIDS, env_vars::SAMPLING_CPUTIME_TIDS);
    }
}

// Creates the CPU HW counter service when the user listed PAPI events, subscribes it to
// the thread registry and hands it to the process sampler, its only reader.
void
setup_cpu_hw_counters()
{
    auto const events = config::get_papi_events();
    if(events.empty())
    {
        return;
    }
    if(!get_use_process_sampling())
    {
        LOG_WARNING(
            "CPU HW counters are disabled: PAPI events are configured but process "
            "sampling is off (ROCPROFSYS_USE_PROCESS_SAMPLING).");
        return;
    }

    auto const mode = config::get_papi_multiplexing() ? backends::papi::multiplexing::on
                                                      : backends::papi::multiplexing::off;
    auto       service   = std::make_shared<services::papi_counter::papi_service<
                backends::papi::wrapper, backends::posix::backend>>();
    auto const countable = countable_cpu_hw_events(*service, events);
    if(countable.empty())
    {
        LOG_WARNING("CPU HW counters are disabled: none of the configured PAPI "
                    "events can be counted here");
        return;
    }
    service->configure(countable, mode);
    // register_thread() throws when no event is counted per thread
    if(!service->thread_events().empty())
    {
        services::threads::get_thread_registry().subscribe(service);
    }
    process_sampler::set_cpu_hw_counters(std::move(service));
}

void
set_metadata_process_start_timestamp(std::uint64_t timestamp)
{
    auto process_info  = trace_cache::get_metadata_registry().get_process_info();
    process_info.start = timestamp;
    trace_cache::get_metadata_registry().set_process(process_info);
}

void
set_metadata_process_end_timestamp(std::uint64_t timestamp)
{
    auto process_info = trace_cache::get_metadata_registry().get_process_info();
    process_info.end  = timestamp;
    trace_cache::get_metadata_registry().set_process(process_info);
}

void
set_metadata_environment_json(const std::string& _environment_json)
{
    auto process_info        = trace_cache::get_metadata_registry().get_process_info();
    process_info.environment = _environment_json;
    trace_cache::get_metadata_registry().set_process(process_info);
}

bool
ensure_initialization(bool _offset, std::int64_t _glob_n, std::int64_t _offset_n)
{
    auto const _exit_info = component::exit_gotcha::get_exit_info();
    if(_exit_info.is_known && _exit_info.exit_code != EXIT_SUCCESS)
    {
        return _offset;
    }

    auto _tid              = utility::get_thread_index();
    auto _peak_num_threads = grow_data(_tid + 1);

    if(_tid > 0 && _tid < _peak_num_threads)
    {
        const auto& _info = thread_info::get();
        LOG_DEBUG("thread info: {}, offset: {}, global counter: {}, offset counter: {}, "
                  "max threads: {}",
                  static_cast<bool>(_info), _offset, _glob_n, _offset_n,
                  _peak_num_threads);
    }

    return _offset;
}

void
finalization_handler()
{
    if(state::process::get() == state::process::Active)
    {
        rocprofsys_finalize();
    }
}

auto
ensure_finalization(bool _static_init = false)
{
    if(config::set_signal_handler(nullptr) == nullptr)
    {
        config::set_signal_handler(&finalization_handler);
    }

    if(_static_init)
    {
        auto const _idx = threading::add_callback(&ensure_initialization);
        if(_idx < 0)
        {
            throw std::runtime_error("failure adding threading callback");
        }
    }

    if(config::set_signal_handler(nullptr) != &finalization_handler)
    {
        throw std::runtime_error(fmt::format(
            "Assignment of signal handler failed. signal handler is {}, expected "
            "{}",
            fmt::format("0x{:X}",
                        reinterpret_cast<uintptr_t>(config::set_signal_handler(nullptr))),
            fmt::format("0x{:X}", reinterpret_cast<uintptr_t>(&finalization_handler))));
    }

    const auto& _info = thread_info::init();
    const auto& _tid  = _info->index_data;
    if(_tid)
    {
        if(_tid->sequent_value != threading::get_id())
        {
            throw std::runtime_error(fmt::format("Error! internal tid != {} :: {}",
                                                 threading::get_id(),
                                                 _tid->sequent_value));
        }
        if(_tid->system_value != threading::get_sys_tid())
        {
            throw std::runtime_error(fmt::format("Error! system tid != {} :: {}",
                                                 threading::get_sys_tid(),
                                                 _tid->system_value));
        }
    }

    if(common::get_env(env_vars::MONOCHROME, false))
    {
        tim::log::monochrome() = true;
    }

    timeout::setup();

    (void) tim::manager::instance();
    (void) tim::settings::shared_instance();

    if(!tim::get_shared_ptr_pair_callback())
    {
        tim::get_shared_ptr_pair_callback() =
            new tim::shared_ptr_pair_callback_t{ [](std::int64_t _n) {
                if(_n == 0)
                {
                    rocprofsys_finalize_hidden();
                }
            } };
    }

    if(_static_init)
    {
        auto const _verbose =
            get_verbose_env() + ((get_debug_env() || get_debug_init()) ? 16 : 0);
        auto const _search_paths = fmt::format(
            "{}:{}:{}:{}:{}", rocprofsys::get_env<std::string>(env_vars::PATH, ""),
            rocprofsys::get_env<std::string>("PWD"), ".",
            rocprofsys::get_env<std::string>("LD_LIBRARY_PATH", ""),
            rocprofsys::get_env<std::string>("LIBRARY_PATH", ""),
            rocprofsys::get_env<std::string>("PATH", ""));
        common::setup_environ(_verbose, _search_paths);
    }

    if(_timemory_manager)
    {
        _timemory_manager->set_write_metadata(-1);
    }

    return scope::destructor{ []() { rocprofsys_finalize_hidden(); } };
}

template <typename... Tp>
struct fini_bundle
{
    using data_type = std::tuple<Tp...>;

    fini_bundle()                                  = default;
    fini_bundle(const fini_bundle&)                = default;
    fini_bundle(fini_bundle&&) noexcept            = default;
    fini_bundle& operator=(const fini_bundle&)     = default;
    fini_bundle& operator=(fini_bundle&&) noexcept = default;

    fini_bundle(std::string_view _label)
    : m_label{ _label }
    {}

    template <typename... Args>
    void start(Args&&... _args)
    {
        (tim::operation::start<Tp>{}(std::get<Tp>(m_data), std::forward<Args>(_args)...),
         ...);
    }

    template <typename... Args>
    void stop(Args&&... _args)
    {
        (tim::operation::stop<Tp>{}(std::get<Tp>(m_data), std::forward<Args>(_args)...),
         ...);
    }

    std::string as_string(bool _print_prefix = true) const
    {
        std::stringstream _ss;
        if(_print_prefix && !m_label.empty())
        {
            _ss << m_label << " : ";
        }
        size_t _idx = 0;
        ((_ss << (_idx++ > 0 ? ", " : "") << std::get<Tp>(m_data)), ...);
        return _ss.str();
    }

    std::string_view m_label;
    data_type        m_data = {};
};

template <typename... Tp>
struct fini_bundle<tim::lightweight_tuple<Tp...>>
{
    using base_type = fini_bundle<Tp...>;
};

using fini_bundle_t = fini_bundle<main_bundle_t>::base_type;

// The wall_clock report is generated from the trace cache, so timemory must not record
// the same data again. A requested wall_clock component is still honoured by that report.
void
drop_wall_clock_from_timemory_components()
{
    auto       kept    = rocprofsys::delimit(tim::settings::global_components());
    auto const removed = std::erase_if(kept, [](const std::string& name) {
        return tim::runtime::enumerate(name) == TIMEMORY_WALL_CLOCK;
    });
    if(removed == 0)
    {
        return;
    }
    auto const remaining               = fmt::format("{}", fmt::join(kept, ","));
    tim::settings::global_components() = remaining;
    config::set_setting_value(std::string{ env_vars::TIMEMORY_COMPONENTS }, remaining);
}
}  // namespace

//======================================================================================//
///
///
///
//======================================================================================//

namespace
{
struct set_env_s  // NOLINT
{};
}  // namespace

extern "C" void
rocprofsys_set_env_hidden(const char* env_name, const char* env_val)
{
    const tim::auto_lock_t _lk{ tim::type_mutex<set_env_s>() };

    static auto _set_envs = std::set<std::string_view>{};
    const bool  _success  = _set_envs.emplace(env_name).second;

    // just search env to avoid initializing the settings
    if(get_debug_init())
    {
        LOG_DEBUG("Setting env: {} = {}", env_name, env_val);
    }

    rocprofsys::set_env(env_name, env_val, 0);

    if(_success && state::process::get() >= state::process::Init)
    {
        LOG_WARNING(
            "rocprofsys_set_env(\"{}\", \"{}\") called after rocprof-sys was "
            "initialized. state = {}. This environment variable will have no effect",
            env_name, env_val, static_cast<int>(state::process::get()));
    }
}

//======================================================================================//
///
///
///
//======================================================================================//

namespace
{
bool                  _set_mpi_called   = false;
std::function<void()> _preinit_callback = []() { get_preinit_bundle()->start(); };

std::vector<std::string>
read_command_line(pid_t _pid)
{
    auto _cmdline = std::vector<std::string>{};
    auto fcmdline = std::stringstream{};
    fcmdline << "/proc/" << _pid << "/cmdline";
    auto ifs = std::ifstream{ fcmdline.str().c_str() };
    if(ifs)
    {
        std::string sarg;
        while(std::getline(ifs, sarg, '\0'))
        {
            _cmdline.push_back(sarg);
        }
        ifs.close();
    }

    return _cmdline;
}

void
rocprofsys_preinit_cache()
{
    const auto        _cmd_line = read_command_line(getpid());
    const std::string _command  = _cmd_line.empty()
                                      ? "rocprofiler-systems"
                                      : fmt::format("{}", fmt::join(_cmd_line, " "));

    std::stringstream _extdata_stream;
    config::print_settings_json(_extdata_stream);

    trace_cache::get_metadata_registry().set_process(
        { .pid         = getpid(),
          .ppid        = getppid(),
          .command     = _command,
          .environment = dump_environment(capture_process_environment()),
          .extdata     = _extdata_stream.str(),
          .start       = 0,
          .end         = 0 });
}

void
rocprofsys_preinit_hidden()
{
    // run once and discard
    _preinit_callback();
    _preinit_callback = []() {};
}

using callback_t = void (*)();
std::mutex              external_pause_resume_callbacks_mutex;
std::vector<callback_t> external_pause_callbacks;
std::vector<callback_t> external_resume_callbacks;

// The callbacks are invoked on a copy, without the mutex held, because a callback
// may call rocprofsys_external_register_pause_callbacks(), which locks the same
// mutex. A callback registered that way runs from the next pause/resume on.
[[nodiscard]] std::vector<callback_t>
copy_external_callbacks(const std::vector<callback_t>& callbacks)
{
    const std::lock_guard<std::mutex> lock{ external_pause_resume_callbacks_mutex };
    return callbacks;
}

void
invoke_external_pause_callbacks()
{
    for(auto* callback : copy_external_callbacks(external_pause_callbacks))
    {
        callback();
    }
}

void
invoke_external_resume_callbacks()
{
    for(auto* callback : copy_external_callbacks(external_resume_callbacks))
    {
        callback();
    }
}

using trace_window_t = rocprofsys::control::triggers::time_window<
    rocprofsys::control::waitable_clocks::steady>;
using posix_trace_window_t = rocprofsys::control::triggers::time_window<
    rocprofsys::control::waitable_clocks::posix>;
using trace_config_t =
    rocprofsys::config::trace_config<rocprofsys::config::default_trace_config_externals>;

// Constructs a time_window<Clock>, which self-registers with the session
// (and its initial action is reflected) as soon as it's constructed. Does
// NOT start the worker thread - that must happen after State::Active, since
// the worker captures its delay/duration reference point (t0) at start()
// time, and starting any earlier lets init-time overhead eat into the
// window.
template <typename Clock>
std::unique_ptr<rocprofsys::control::triggers::time_window<Clock>>
make_time_window(
    std::shared_ptr<rocprofsys::control::session> session, Clock& clock,
    rocprofsys::control::triggers::time_window_specs specs,
    rocprofsys::control::scope event_scope = rocprofsys::control::scope::global)
{
    using window_t = rocprofsys::control::triggers::time_window<Clock>;
    return std::make_unique<window_t>(std::move(session), clock, specs, event_scope);
}

rocprofsys::control::waitable_clocks::steady               g_trace_window_clock;
rocprofsys::control::waitable_clocks::steady               g_sampling_dur_window_clock;
std::optional<rocprofsys::control::waitable_clocks::posix> g_posix_window_clock;
std::unique_ptr<trace_window_t>                            g_trace_window;
std::unique_ptr<posix_trace_window_t>                      g_posix_trace_window;
std::unique_ptr<trace_window_t>                            g_sampling_dur_window;

void
stop_time_windows()
{
    const auto stop_and_reset = [](auto& window) {
        if(window)
        {
            window->stop();
        }
        window.reset();
    };
    stop_and_reset(g_sampling_dur_window);
    stop_and_reset(g_trace_window);
    stop_and_reset(g_posix_trace_window);
}
}  // namespace

extern "C" void
rocprofsys_external_register_pause_callbacks(void (*pause_fn)(), void (*resume_fn)())
{
    const std::lock_guard<std::mutex> _lk{ external_pause_resume_callbacks_mutex };

    if(pause_fn)
    {
        external_pause_callbacks.emplace_back(pause_fn);
    }

    if(resume_fn)
    {
        external_resume_callbacks.emplace_back(resume_fn);
    }
}

extern "C" void
rocprofsys_set_mpi_hidden(bool use)
{
    static bool       _once = false;
    const static bool _arg  = use;

    // this function may be called multiple times if multiple libraries are instrumented
    // we want to guard against multiple calls which with different arguments
    if(_once && _arg == use)
    {
        return;
    }
    _once = true;

    // just search env to avoid initializing the settings
    if(get_debug_init())
    {
        LOG_DEBUG("use: {}", (use) ? "y" : "n");
    }

    _set_mpi_called = true;

    if(use && state::process::get() == state::process::PreInit)
    {
        rocprofsys::set_env(env_vars::USE_PID, "ON", 1);
    }
    else if(!use)
    {
        trait::runtime_enabled<mpi_gotcha_t>::set(false);
    }

    if(state::process::get() >= state::process::Init)
    {
        LOG_WARNING(
            "rocprofsys_set_mpi(use={}) called after rocprof-sys was "
            "initialized. state = {}. MPI support may not be properly initialized. Use "
            "ROCPROFSYS_USE_MPIP=ON and ROCPROFSYS_USE_PID=ON to ensure full support",
            use, static_cast<int>(state::process::get()));
    }

    rocprofsys_preinit_hidden();
}

//======================================================================================//

extern "C" void
rocprofsys_init_library_hidden()
{
    auto const _tid = threading::get_id();
    (void) _tid;

    auto const _debug_init = get_debug_init();

    int _selinux_mode = 0;
    {
        std::ifstream _fenforcing{ "/sys/fs/selinux/enforce" };
        if(!(_fenforcing >> _selinux_mode))
        {
            _selinux_mode = 0;
        }
        _fenforcing.close();
    }

    if(_selinux_mode == 1)
    {
        LOG_DEBUG("/sys/fs/selinux/enforce has a value of {}.", _selinux_mode);
        LOG_CRITICAL("SELinux enforcing mode detected. Consider disabling SELinux "
                     "or configure permissive mode with 'sudo setenforce 0'. Aborting.");
        std::exit(EXIT_FAILURE);
    }

    library_checker::check_profiler_hub_version_mismatch();
    library_checker::check_rocprofiler_sdk_version_mismatch<
        backends::rocprofiler_sdk::backend<rocprofiler_sdk::wrapper>>();

    if(_debug_init)
    {
        LOG_DEBUG("State is {}...", state::process::get());
    }

    if(state::process::get() != state::process::PreInit)
    {
        throw std::runtime_error(
            fmt::format("State is not PreInit :: {}", state::process::get()));
    }

    if(state::process::get() != state::process::PreInit)
    {
        return;
    }
    if(rocprofsys_init_library_done.exchange(true))
    {
        return;
    }

    // Runs again on re-attach, so each attach session gets its own run clock.
    output::registry::instance().start_new_session();

    auto const _thread_state_guard = state::thread::scoped(state::thread::Internal);

    if(_debug_init)
    {
        LOG_DEBUG("State is {}. Setting to {}...", state::process::get(),
                  state::process::Init);
        LOG_DEBUG("Calling backtrace once so that the one-time call of malloc in "
                  "glibc's backtrace() occurs...");
    }

    {
        std::stringstream _ss{};
        timemory_print_backtrace<16>(_ss);
        (void) _ss;
    }

    state::process::set(state::process::Init);

    if(state::process::get() != state::process::Init)
    {
        throw std::runtime_error(
            fmt::format("state::process::set(state::process::Init) failed. state "
                        "is {}",
                        state::process::get()));
    }

    if(_debug_init)
    {
        LOG_DEBUG("Configuring settings...");
    }

    // configure the settings
    configure_settings();

    // Sampling offloads to a temporary file; fail now instead of aborting later from
    // a sampling thread once the application is already running.
    if(!get_use_causal() && get_use_sampling() && get_use_tmp_files() &&
       !config::get_tmp_file("sampling")->touch())
    {
        LOG_CRITICAL("Cannot create the sampling temporary file. Aborting.");
        std::exit(EXIT_FAILURE);
    }

    // Disable Timemory console output for specified ranks
    if(!config::output_filtering::is_log_output_enabled_for_current_mpi_rank())
    {
        auto const* _settings = tim::settings::instance();
        if(_settings)
        {
            _settings->cout_output() = false;
            _settings->verbose()     = -1;
            _settings->banner()      = false;
        }
    }

    auto const _debug_value = get_debug();
    if(_debug_init)
    {
        config::set_setting_value(std::string{ env_vars::DEBUG_MODE }, true);
    }
    const scope::destructor _debug_dtor{ [_debug_value, _debug_init]() {
        if(_debug_init)
        {
            config::set_setting_value(std::string{ env_vars::DEBUG_MODE }, _debug_value);
        }
    } };
}

//======================================================================================//

extern "C" bool
rocprofsys_init_tooling_hidden(void)
{
    if(get_env(env_vars::MONOCHROME, false))
    {
        tim::log::monochrome() = true;
    }

    if(!rocprofsys::get_env(env_vars::INIT_TOOLING, true))
    {
        rocprofsys_init_library_hidden();
        return false;
    }

    auto const _debug_init = get_debug_init();

    if(_debug_init)
    {
        LOG_DEBUG("State is {}...", state::process::get());
    }

    if(state::process::get() != state::process::PreInit)
    {
        return false;
    }

    pid_t expected = 0;
    if(!rocprofsys_init_tooling_done.compare_exchange_strong(expected, getpid()))
    {
        return false;
    }

    auto const _thread_state_guard = state::thread::scoped(state::thread::Internal);

    if(state::process::get() == state::process::Init)
    {
        throw std::runtime_error(
            fmt::format("{} called after rocprofsys_init_library() was explicitly called",
                        __FUNCTION__));
    }

    LOG_DEBUG("Instrumentation mode: {}", config::get_mode());

    if(_debug_init)
    {
        LOG_DEBUG("Calling rocprofsys_init_library()...");
    }

    rocprofsys_init_library_hidden();

    if(_debug_init)
    {
        LOG_DEBUG("Printing banner...");
    }

    print_banner();

    auto const _dtor = scope::destructor{ []() {
        // if set to finalized, don't continue
        if(state::process::get() > state::process::Active)
        {
            return;
        }

        rocprofsys_preinit_cache();

#if(defined(ROCPROFSYS_USE_MPI_HEADERS) && ROCPROFSYS_USE_MPI_HEADERS > 0) ||            \
    (defined(ROCPROFSYS_USE_MPI) && ROCPROFSYS_USE_MPI > 0)

        component::mpi_gotcha::subscribe_to_init_event([](int rank, int size) {
            // Captured again rather than reusing the preinit snapshot: it is a cheap walk
            // of environ, and MPI_Init replaces the stored environment as a whole.
            auto environment                   = capture_process_environment();
            environment["MPI_COMM_WORLD_RANK"] = rank;
            environment["MPI_COMM_WORLD_SIZE"] = size;

            set_metadata_environment_json(dump_environment(environment));
        });
#endif

        // Before the sampler is set up and the main thread is registered
        setup_cpu_hw_counters();

        if(get_use_process_sampling())
        {
            ROCPROFSYS_SCOPED_SAMPLING_ON_CHILD_THREADS(false);
            process_sampler::setup();
        }
        if(get_use_causal())
        {
            {
                ROCPROFSYS_SCOPED_SAMPLING_ON_CHILD_THREADS(false);
                causal::sampling::setup();
            }
            push_enable_sampling_on_child_threads(get_use_causal());
            sampling::unblock_signals();
        }
        else if(get_use_legacy_callstack_sampling())
        {
            {
                ROCPROFSYS_SCOPED_SAMPLING_ON_CHILD_THREADS(false);
                sampling::setup();
            }
            push_enable_sampling_on_child_threads(get_use_sampling());
            sampling::unblock_signals();
        }
        get_main_bundle()->start();
        LOG_DEBUG("State: {} -> state::process::Active", state::process::get());

        {
            ROCPROFSYS_SCOPED_SAMPLING_ON_CHILD_THREADS(false);
            trace_cache::get_buffer_storage().start(getpid());
        }

        auto const use_callstack_sampling = get_use_callstack_sampling();
        // After storage starts (the call-stack sampler stores its stream there) and
        // before the sampling window registers, so that the window's initial pause
        // reaches it.
        if(use_callstack_sampling)
        {
            ROCPROFSYS_SCOPED_SAMPLING_ON_CHILD_THREADS(false);
            log_callstack_sampler_limits();
            auto const store_chunk = [](std::span<const std::byte> chunk) {
                auto bytes = std::vector<std::uint8_t>(chunk.size());
                std::memcpy(bytes.data(), chunk.data(), chunk.size());
                trace_cache::get_buffer_storage().store(
                    trace_cache::callstack_chunk{ std::move(bytes) });
            };
            // Nothing else registers some of the sampled threads (e.g. the main thread
            // with a trace delay), and rocpd throws on a slice of an unknown thread.
            auto const register_thread = [](services::threads::pid_type tid) {
                utility::thread_metadata_source{}.register_thread(
                    static_cast<std::uint64_t>(tid));
            };
            services::callstack::setup(config::get_sampling_cputime_freq(), store_chunk,
                                       register_thread);
        }

        rocprofiler_sdk::set_session(get_control_session());

        {
            using shmem_t = component::shmem_gotcha<rocprofsys::DefaultSHMEMPolicy>;
            using ucx_t   = component::ucx_gotcha<rocprofsys::DefaultUCXPolicy>;

            // clang-format off
            auto subscribers = std::to_array<control::subscriber>({
                { .on_pause = &rocprofiler_sdk::pause, .on_resume = &rocprofiler_sdk::resume, .name = "rocm", .scopes = { control::scope::global } },
                { .on_pause = use_callstack_sampling ? &services::callstack::pause : &sampling::pause, .on_resume = use_callstack_sampling ? &services::callstack::resume : &sampling::resume, .name = "sampling",
                  .scopes = { control::scope::global, control::scope::sampling } },
                { .on_pause = &component::pause_mpip, .on_resume = &component::resume_mpip, .name = "mpi", .scopes = { control::scope::global } },
                { .on_pause = &ucx_t::pause, .on_resume = &ucx_t::resume, .name = "ucx", .scopes = { control::scope::global } },
                { .on_pause = &shmem_t::pause, .on_resume = &shmem_t::resume, .name = "shmem", .scopes = { control::scope::global } },
                { .on_pause = &component::vaapi_gotcha::pause, .on_resume = &component::vaapi_gotcha::resume, .name = "vaapi", .scopes = { control::scope::global } },
                { .on_pause = &::rocprofsys::pthread_gotcha::pause, .on_resume = &::rocprofsys::pthread_gotcha::resume, .name = "pthread", .scopes = { control::scope::global } },
                { .on_pause = &component::numa_gotcha::pause, .on_resume = &component::numa_gotcha::resume, .name = "numa", .scopes = { control::scope::global } },
                { .on_pause = &rocprofsys::kokkosp::pause, .on_resume = &rocprofsys::kokkosp::resume, .name = "kokkos", .scopes = { control::scope::global } },
                { .on_pause = &process_sampler::pause, .on_resume = &process_sampler::resume, .name = "process_sampler", .scopes = { control::scope::global } },
                { .on_pause = &invoke_external_pause_callbacks, .on_resume = &invoke_external_resume_callbacks, .name = "external", .scopes = { control::scope::global } },
            });
            // clang-format on
            for(auto& sub : subscribers)
            {
                get_control_session()->subscribe(std::move(sub));
            }

            // Every subscriber above must be registered before any trigger
            // constructed below: a trigger's registration broadcasts a
            // pause/resume transition immediately, so a subscriber added
            // afterward would miss it.
            if(auto trace_specs = trace_config_t::get_trace_specs(); !trace_specs.empty())
            {
                const auto& spec  = trace_specs.front();
                const auto  delay = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::duration<double>{ spec.delay });
                const auto dur = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::duration<double>{ spec.duration });

                // Safety-net subscriber for category-traited recording paths
                // (timemory storage, trace-cache events from callbacks not
                // covered by a subsystem pause subscriber).
                get_control_session()->subscribe(
                    { .on_pause =
                          []() {
                              categories::disable_categories(
                                  config::get_enabled_categories());
                          },
                      .on_resume =
                          []() {
                              categories::enable_categories(
                                  config::get_enabled_categories());
                          },
                      .name   = "trace_categories",
                      .scopes = { control::scope::global } });

                if(trace_config_t::get_trace_period_clock_id() ==
                   CLOCK_PROCESS_CPUTIME_ID)
                {
                    g_posix_window_clock.emplace(CLOCK_PROCESS_CPUTIME_ID);
                    g_posix_trace_window =
                        make_time_window(get_control_session(), *g_posix_window_clock,
                                         { .delay = delay, .duration = dur });
                }
                else
                {
                    g_trace_window =
                        make_time_window(get_control_session(), g_trace_window_clock,
                                         { .delay = delay, .duration = dur });
                }
            }

            // The legacy sampler delays each thread's timers itself; the new call-stack
            // sampler starts paused for the delay through this window.
            const auto samp_delay =
                use_callstack_sampling ? config::get_sampling_delay() : 0.0;
            const auto samp_dur = config::get_sampling_duration();
            if(samp_delay > 0.0 || samp_dur > 0.0)
            {
                g_sampling_dur_window = make_time_window(
                    get_control_session(), g_sampling_dur_window_clock,
                    { .delay = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::duration<double>{ samp_delay }),
                      .duration = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::duration<double>{ samp_dur }) },
                    control::scope::sampling);
            }

            rocprofiler_sdk::create_roctx_trigger();
        }

        // For a host-only workload the OpenMP runtime discovers tools after this
        // returns, so the SDK must come up now. Re-entry here is expected and stops
        // at the rocprofsys_init_tooling_done guard above.
        if(get_use_ompt())
        {
            rocprofiler_sdk::setup();
        }

        services::threads::get_thread_registry().register_main_thread();

        state::process::set(
            state::process::Active);  // set to active as very last operation
        process_sampler::start();

        if(g_trace_window)
        {
            g_trace_window->start();
        }
        if(g_posix_trace_window)
        {
            g_posix_trace_window->start();
        }
        if(g_sampling_dur_window)
        {
            g_sampling_dur_window->start();
        }
    } };

    ROCPROFSYS_SCOPED_SAMPLING_ON_CHILD_THREADS(false);

    // ideally these have already been started
    rocprofsys_preinit_hidden();

    // start these gotchas once settings have been initialized
    if(get_init_bundle())
    {
        get_init_bundle()->start();
    }

    if(get_use_ucx())
    {
        LOG_DEBUG("Setting up UCX traces...\n");
        component::ucx_gotcha<rocprofsys::DefaultUCXPolicy>::start();
    }

    if(get_use_shmem())
    {
        LOG_DEBUG("Setting up OpenSHMEM traces...\n");
        component::shmem_gotcha<rocprofsys::DefaultSHMEMPolicy>::start();
    }

    if(get_use_vaapi_tracing())
    {
        LOG_DEBUG("Setting up VA-API traces...");
        component::vaapi_gotcha::start();
    }

    if(get_use_legacy_callstack_sampling())
    {
        sampling::block_signals();
    }

    if(get_use_causal())
    {
        causal::start_experimenting();
    }

    if(get_use_timemory())
    {
        drop_wall_clock_from_timemory_components();
        comp::user_global_bundle::global_init();
        if(!rocprofsys::delimit(tim::settings::global_components()).empty())
        {
            instrumentation_bundle_t::get_initializer() =
                [](instrumentation_bundle_t& _bundle) {
                    _bundle.initialize<comp::user_global_bundle>();
                };
            tracing::enable_timemory_components();
        }
    }

    categories::setup();

    static auto const _ensure_finalization = ensure_finalization();

    return true;
}

//======================================================================================//

extern "C" void
rocprofsys_init_hidden(const char* _mode, bool _is_binary_rewrite, const char* _argv0_c)
{
    static int  _total_count = 0;
    static auto _args = std::make_pair(std::string_view{ _mode }, _is_binary_rewrite);

    auto const _count   = _total_count++;
    auto       _mode_sv = std::string_view{ _mode };
    auto       _argv0   = _argv0_c ? std::string{ _argv0_c } : config::get_exe_name();
    // this function may be called multiple times if multiple libraries are instrumented
    // we want to guard against multiple calls which with different arguments
    if(_count > 0 &&
       std::tie(_args.first, _args.second) == std::tie(_mode_sv, _is_binary_rewrite))
    {
        return;
    }

    if(_count > 0 &&
       std::tie(_args.first, _args.second) != std::tie(_mode_sv, _is_binary_rewrite))
    {
        throw std::runtime_error(fmt::format(
            "rocprofsys_init(...) called multiple times with different arguments for "
            "mode and/or is_binary_rewrite:"
            "\n    Invocation #1: rocprofsys_init(mode={}, is_binary_rewrite={}, ...)"
            "\n    Invocation #{}: rocprofsys_init(mode={}, is_binary_rewrite={}, ...)",
            _args.first, _args.second, _count + 1, _mode, _is_binary_rewrite));
    }

    // always the first
    (void) state::process::get();
    (void) tracing::push_count();
    (void) tracing::pop_count();

    if(state::process::get() >= state::process::Init)
    {
        if(std::string_view{ _mode } != "trace" && std::string_view{ _mode } != "Trace")
        {
            LOG_WARNING(
                "rocprofsys_init(mode={}, is_binary_rewrite={}, argv0={}) "
                "called after rocprof-sys was initialized. state = {}. Mode-based "
                "settings (via -M <MODE> passed to rocprof-sys exe) may not be "
                "properly configured.",
                _mode, std::to_string(_is_binary_rewrite), _argv0, state::process::get());
        }
    }

    tracing::get_finalization_functions().emplace_back([_argv0_c]() {
        if(state::process::get() != state::process::Active)
        {
            throw std::runtime_error(
                fmt::format("Finalizer function for popping main invoked in non-active "
                            "state :: state = {}",
                            state::process::get()));
        }
        if(state::process::get() == state::process::Active)
        {
            // Runtime instrumentation passes an empty name, so no region has this name
            // and there is nothing to pop. A non-empty name only comes from the
            // rocprof-sys-dl main wrapper (binary rewrite and rocprof-sys-run), which
            // pops and finalizes right after main() returns, so that path never reaches
            // this finalizer from a thread-local destructor.
            if(_argv0_c && *_argv0_c == '\0')
            {
                LOG_DEBUG("Skipping rocprofsys_pop_trace: no program name was provided");
                return;
            }
            // rocprofsys_postinit pushes the region with the file name only
            auto _name = path::filename(_argv0_c ? std::string{ _argv0_c }
                                                 : config::get_exe_name());
            // if main hasn't been popped yet, pop it
            LOG_DEBUG("Running rocprofsys_pop_trace({})...", _name);
            rocprofsys_pop_trace_hidden(_name.c_str());
        }
    });

    std::atexit([]() {
        // if active (not already finalized) then we should finalize
        if(state::process::get() == state::process::Active)
        {
            rocprofsys_finalize_hidden();
        }
    });

    set_metadata_process_start_timestamp(clocks::timeline::now_ns());

    if(get_debug_env() || get_verbose_env() > 2)
    {
        LOG_DEBUG("mode: {} | is binary rewrite: {} | command: {}", _mode,
                  (_is_binary_rewrite) ? "y" : "n", _argv0);
    }

    rocprofsys::set_env(env_vars::MODE, _mode, 0);
    config::is_binary_rewrite() = _is_binary_rewrite;

    if(_set_mpi_called)
    {
        rocprofsys_preinit_hidden();
    }
}

//======================================================================================//

extern "C" void
rocprofsys_reset_preload_hidden(void)
{
    rocprofsys::set_env(env_vars::PRELOAD, "0", 1);
    auto&& _preload_libs = common::get_env("LD_PRELOAD", std::string{});
    if(_preload_libs.find("librocprof-sys") != std::string::npos)
    {
        auto _modified_preload = std::string{};
        for(const auto& itr : delimit(_preload_libs, ":"))
        {
            if(itr.find("librocprof-sys") != std::string::npos)
            {
                continue;
            }
            _modified_preload += fmt::format(":{}", itr);
        }
        if(!_modified_preload.empty() && _modified_preload.starts_with(':'))
        {
            _modified_preload = _modified_preload.substr(1);
        }

        rocprofsys::set_env("LD_PRELOAD", _modified_preload, 1);
    }
}

//======================================================================================//

namespace
{
void
finalize_session(rocprofiler_sdk::client_registration registration)
{
    // Prevent multiple finalization calls (e.g., from atexit handlers after reset_state)
    if(rocprofsys_finalization_done.exchange(true))
    {
        LOG_DEBUG("Finalization already completed. Skipping.");
        return;
    }

    // disable thread id recycling during finalization
    threading::recycle_ids() = false;
    // disable initialization callback
    threading::remove_callback(&ensure_initialization);

    const bool  is_child = is_child_process();
    const pid_t pid      = getpid();
    state::thread::set(state::thread::Completed);

    // return if not active
    if(state::process::get() != state::process::Active)
    {
        LOG_DEBUG("State = {}. Finalization skipped", state::process::get());
        return;
    }

    set_metadata_process_end_timestamp(clocks::timeline::now_ns());

    if(is_child)
    {
        state::process::set(state::process::Finalized);

        // Join the call-stack sampler's worker and flush its last chunk before the cache
        // shuts down.
        if(get_use_callstack_sampling())
        {
            services::callstack::stop();
        }

        // Flush buffered traces in case of child process

        LOG_DEBUG("Shutting down control session...");
        get_control_session()->shutdown();

        LOG_DEBUG("Shutting down ROCm...");
        rocprofiler_sdk::shutdown(registration);

        auto&      _manager = rocprofsys::trace_cache::cache_manager::get_instance();
        const auto _agents  = get_agent_manager_instance().get_agents();
        _manager.shutdown();
        const auto metadata_filepath =
            trace_cache::utility::get_metadata_filepath(get_root_process_id(), pid);
        _manager.get_metadata_registry().save_to_file(metadata_filepath, _agents);

        std::quick_exit(EXIT_SUCCESS);
        return;
    }

    LOG_INFO("Finalizing rocprof-sys...");

    // Before the windows go: a window that ends removes its pause, and that resumes the
    // sampler.
    if(get_use_callstack_sampling())
    {
        services::callstack::stop();
    }

    stop_time_windows();

    sampling::block_samples();

    thread_info::set_stop(clocks::timeline::now_ns());

    tim::signals::block_signals(get_sampling_signals(),
                                tim::signals::sigmask_scope::process);

    rocprofsys_reset_preload_hidden();

    // some functions called during finalization may alter the push/pop count so we need
    // to save them here
    auto _push_count = tracing::push_count().load();
    auto _pop_count  = tracing::pop_count().load();

    // e.g. rocprofsys_pop_trace("main");
    if(_push_count > _pop_count)
    {
        for(auto const& itr : tracing::get_finalization_functions())
        {
            itr();
            ++_pop_count;
        }
    }

    state::process::set(state::process::Finalized);

    push_enable_sampling_on_child_threads(false);
    set_sampling_on_all_future_threads(false);

    // if the categories are not enabled, it can/will suppress generating output for data
    // in category
    categories::enable_categories();

    auto const _debug_init  = get_debug_finalize();
    auto const _debug_value = get_debug();
    if(_debug_init)
    {
        config::set_setting_value(std::string{ env_vars::DEBUG_MODE }, true);
    }
    const scope::destructor _debug_dtor{ [_debug_value, _debug_init]() {
        if(_debug_init)
        {
            config::set_setting_value(std::string{ env_vars::DEBUG_MODE }, _debug_value);
        }
    } };

    auto& _thread_bundle = thread_data<thread_bundle_t>::instance();
    if(_thread_bundle)
    {
        _thread_bundle->stop();
    }

    if(get_verbose() >= 1 || get_debug())
    {
        if(dmp::rank() == 0)
        {
            config::print_settings(
                rocprofsys::get_env<bool>(env_vars::PRINT_ENV, get_debug()));
        }
    }

    LOG_DEBUG("rocprofsys_push_trace/rocprofsys_push_trace_with_args :: called {}",
              _push_count);
    LOG_DEBUG("rocprofsys_pop_trace  :: called {}", _pop_count);

    tim::signals::enable_signal_detection({ tim::signals::sys_signal::Interrupt },
                                          [](int) {});

    LOG_DEBUG("Copying over all timemory hash information to main thread...");
    tracing::copy_timemory_hash_ids();

    // stop the main bundle which has stats for run
    if(get_main_bundle())
    {
        LOG_DEBUG("Stopping main bundle...");
        get_main_bundle()->stop();
    }

    fini_bundle_t _finalization{};
    _finalization.start();

    if(get_use_ucx())
    {
        LOG_DEBUG("Shutting down UCX tracing...\n");
        component::ucx_gotcha<rocprofsys::DefaultUCXPolicy>::shutdown();
    }

    if(get_use_shmem())
    {
        LOG_DEBUG("Shutting down OpenSHMEM tracing...\n");
        component::shmem_gotcha<rocprofsys::DefaultSHMEMPolicy>::shutdown();
    }

    if(get_use_vaapi_tracing())
    {
        LOG_DEBUG("Shutting down VA-API tracing...");
        component::vaapi_gotcha::shutdown();
    }

    LOG_DEBUG("Thread registry at finalization: {}",
              services::threads::get_thread_registry().dump());

    if(get_use_process_sampling())
    {
        LOG_DEBUG("Shutting down background sampler...");
        process_sampler::shutdown();
    }

    LOG_DEBUG("Shutting down control session...");
    get_control_session()->shutdown();

    // -----------------------------------------------------------------------
    // Causal-profiling shutdown must happen BEFORE rocprofiler_sdk::shutdown().
    //
    // Why: rocprofiler_sdk uses a PTL (Portable Threading Library) thread pool
    //   whose workers call pthread_cond_wait while waiting for async work.  That
    //   call is intercepted by blocking_gotcha, which injects causal delay credits
    //   after every blocking operation.  When the SDK tries to drain its buffers
    //   and join its workers, the workers are stuck inside the blocking_gotcha
    //   wrapper; because blocking_gotcha::shutdown() has not yet been called, the
    //   wrapper keeps accumulating and applying delays and the workers never return
    //   — a deadlock that prevents the process from shutting down cleanly.
    //
    // Fix 1 – disable blocking_gotcha BEFORE the SDK shutdown so that any
    //   future pthread_cond_wait calls (or in-flight ones completing their
    //   postblock step) bypass the delay logic and return immediately.
    //
    // Fix 2 – write the causal output files BEFORE the SDK shutdown.  This
    //   ensures output is on disk even if SDK shutdown takes longer than expected.
    //
    // -----------------------------------------------------------------------
    if(get_use_causal())
    {
        LOG_DEBUG("Disabling causal blocking interceptors before SDK shutdown...");
        causal::component::causal_gotcha::shutdown();

        LOG_DEBUG("Writing causal output before SDK shutdown...");
        causal::finish_experimenting();
    }

    LOG_DEBUG("Shutting down ROCm...");
    rocprofiler_sdk::shutdown(registration);

    LOG_DEBUG("Stopping and destroying instrumentation bundles...");
    auto* _bundles = instrumentation_bundles::get();
    for(size_t i = 0; _bundles && i < thread_info::get_peak_num_threads(); ++i)
    {
        if(i >= _bundles->size())
        {
            continue;
        }
        const auto& _info = thread_info::get(i, SequentTID);
        auto&       itr   = _bundles->at(i);
        while(itr != nullptr && !itr->empty())
        {
            if(_info->is_offset)
            {
                ++_pop_count;
            }
            LOG_WARNING("Instrumentation bundle on thread {} (TID={}) "
                        "with label '{}' was not stopped.",
                        i, itr->back()->tid(), itr->back()->key());

            itr->back()->stop();
            itr->back()->pop();
            itr->pop_back();
        }
    }

    // stop the main gotcha which shuts down the pthread gotchas
    if(get_init_bundle())
    {
        LOG_DEBUG("Stopping main gotcha...");
        get_init_bundle()->stop();

        pthread_gotcha::shutdown();
        component::numa_gotcha::shutdown();
    }

    // stop the gotcha bundle
    if(get_preinit_bundle())
    {
        LOG_DEBUG("Shutting down miscellaneous gotchas...");
        get_preinit_bundle()->stop();
        component::mpi_gotcha::shutdown();
    }

    if(get_use_causal())
    {
        LOG_DEBUG("Shutting down causal sampling...");
        causal::sampling::shutdown();
    }

    if(get_use_legacy_callstack_sampling())
    {
        LOG_DEBUG("Shutting down sampling...");
        sampling::shutdown();
    }

    LOG_TRACE("Reporting the process- and thread-level metrics...");
    // report the high-level metrics for the process
    if(get_main_bundle())
    {
        std::string _msg = get_main_bundle()->as_string();
        auto const  _pos = _msg.find(">>>  ");
        if(_pos != std::string::npos)
        {
            _msg = _msg.substr(_pos + 5);
        }
        LOG_INFO("{}", _msg);
        LOG_DEBUG("Resetting main bundle...");
        get_main_bundle()->reset();
    }

    // print out thread-data if they are not still running
    // if they are still running (e.g. thread-pool still alive), the
    // thread-specific data will be wrong if try to stop them from
    // the main thread.
    const bool _thr_verbose = config::get_use_causal() || config::get_verbose() > 0;
    if(thread_data<thread_bundle_t>::get())
    {
        for(auto& itr : *thread_data<thread_bundle_t>::get())
        {
            if(itr && itr->get<comp::wall_clock>() &&
               !itr->get<comp::wall_clock>()->get_is_running())
            {
                std::string _msg = itr->as_string();
                auto const  _pos = _msg.find(">>>  ");
                if(_pos != std::string::npos)
                {
                    _msg = _msg.substr(_pos + 5);
                }
                if(_thr_verbose)
                {
                    LOG_INFO("{}", _msg);
                }
            }
        }
    }

    // ensure that all the MT instances are flushed
    if(get_use_legacy_callstack_sampling())
    {
        LOG_DEBUG("Post-processing the sampling backtraces...");
        sampling::post_process();
    }

    if(get_use_callstack_sampling())
    {
        services::callstack::post_process();
    }

    if(get_use_process_sampling())
    {
        LOG_DEBUG("Post-processing the system-level samples...");
        process_sampler::post_process();
    }

    if(get_use_code_coverage())
    {
        LOG_DEBUG("Post-processing the code coverage...");
        coverage::post_process();
    }

    tracing::copy_timemory_hash_ids();

    // Flush any pending region cache entries (e.g., main entry point that wasn't
    // explicitly stopped before finalization)
    LOG_DEBUG("Flushing pending region cache entries...");
    rocprofsys_flush_pending_region_cache_hidden();

    {
        auto& _manager = rocprofsys::trace_cache::cache_manager::get_instance();
        _manager.shutdown();

        rocprofsys::progress::bar_options _bar_opts;
        _bar_opts.verbose = config::get_verbose();

        rocprofsys::progress::tracker _tracker{ [_bar_opts](std::string   _label,
                                                            std::uint64_t _total) {
            auto const                _bar = std::make_shared<rocprofsys::progress::bar>(
                std::move(_label), _total, _bar_opts);
            return rocprofsys::progress::progress_callback{ [_bar](std::uint64_t _delta) {
                _bar->on_advance(_delta);
            } };
        } };

        // Post-processing threads are profiler threads. set(), not scoped(): push is a
        // no-op once Completed.
        auto const prior_thread_state = state::thread::set(state::thread::Internal);
        const scope::destructor restore_thread_state{ [prior_thread_state]() {
            state::thread::set(prior_thread_state);
        } };
        _manager.post_process_bulk(_tracker);
    }

    if(_timemory_manager && _timemory_manager != nullptr)
    {
        _timemory_manager->add_metadata([pid](auto& archive) {
            auto maps  = tim::procfs::read_maps(pid);
            auto _libs = std::set<std::string>{};
            for(auto& itr : maps)
            {
                auto&& _path = itr.pathname;
                if(!_path.empty() && _path.at(0) != '[' && path::is_regular_file(_path))
                {
                    _libs.emplace(_path);
                }
            }
            archive(tim::cereal::make_nvp("memory_maps_files", _libs),
                    tim::cereal::make_nvp("memory_maps", maps));
        });

        static auto const* attach_add_session_id =
            getenv(env_vars::REATTACH_ADD_SESSION_ID);
        static auto session_id = 0;

        if(attach_add_session_id)
        {
            settings::default_process_suffix() = fmt::format("%pid%-{}", session_id++);
        }

        // Disable Timemory file output for disabled ranks
        if(!config::output_filtering::is_file_output_enabled_for_current_mpi_rank())
        {
            auto const* _settings = tim::settings::instance();
            if(_settings)
            {
                _settings->file_output() = false;
                _settings->text_output() = false;
                _settings->json_output() = false;
            }
        }

        LOG_DEBUG("Finalizing timemory...");
        tim::timemory_finalize(_timemory_manager.get());

        auto _cfg       = settings::compose_filename_config{};
        _cfg.use_suffix = config::get_use_pid();
        _cfg.suffix     = settings::default_process_suffix();
        _timemory_manager->write_metadata(settings::get_global_output_prefix(),
                                          "rocprofsys", _cfg);

        if(config::get_use_timemory())
        {
            auto const _components = config::get_setting_value<std::string>(
                                         std::string{ env_vars::TIMEMORY_COMPONENTS })
                                         .value_or("");

            for(auto&& _comp_name : rocprofsys::delimit(_components, ",; "))
            {
                if(_comp_name.empty())
                {
                    continue;
                }

                output::registry::instance().register_file(
                    settings::compose_output_filename(_comp_name, "txt", _cfg), pid);
                output::registry::instance().register_file(
                    settings::compose_output_filename(_comp_name, "json", _cfg), pid);
            }
        }
    }

    if(config::output_filtering::is_log_output_enabled_for_current_mpi_rank())
    {
        output::registry::instance().record_process(output::process_metadata{
            .pid = pid, .ppid = getppid(), .command = config::get_exe_name() });

        std::cout << output::registry::instance().format_summary();
    }

    categories::shutdown();

    _finalization.stop();

    if(_push_count > _pop_count)
    {
        LOG_WARNING("rocprofsys_push_trace/rocprofsys_push_trace_with_args was called "
                    "more times than rocprofsys_pop_trace. This is not fatal, but trace "
                    "output will not include regions that were still open during "
                    "finalization :: pushed: {} vs. popped: {}.",
                    _push_count, _pop_count);
    }

    // debug::close_file();
    config::finalize();

    LOG_DEBUG("Finalized: {}", _finalization.as_string());

    tim::signals::enable_signal_detection(
        { tim::signals::sys_signal::SegFault, tim::signals::sys_signal::Stop },
        [](int) {});

    common::destroy_static_objects();

    // Note: rocprofsys_init_library_done, rocprofsys_init_tooling_done, and state are NOT
    // reset here. They are only reset during re-attach (in rocprofiler-sdk.cpp) when
    // explicitly preparing for a new session. Resetting them during normal exit
    // can cause crashes if cleanup code triggers reinitialization.
}
}  // namespace

extern "C" void
rocprofsys_finalize_hidden(void)
{
    finalize_session(rocprofiler_sdk::client_registration::release);
}

extern "C" void
rocprofsys_finalize_attach_session_hidden(void)
{
    finalize_session(rocprofiler_sdk::client_registration::keep);
}

extern "C" void
rocprofsys_set_finalization_done_hidden(void)
{
    rocprofsys_finalization_done.store(true);
}

extern "C" void
rocprofsys_reset_for_reattach_hidden(void)
{
    rocprofsys_finalization_done.store(false);
    rocprofsys_init_library_done.store(false);
    rocprofsys_init_tooling_done.store(0);
    ::rocprofsys::reset_database_path_memo();
    ::rocprofsys::refresh_output_format_settings();
    ::rocprofsys::state::process::reset();
}

//======================================================================================//

namespace
{
auto _ensure_finalization = ensure_finalization(true);
auto _manager             = tim::manager::instance();
auto _settings            = tim::settings::shared_instance();
}  // namespace
