// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common.hpp"
#include "common/defines.h"
#include "common/environment.hpp"
#include "state.hpp"
#include "timemory.hpp"
#include <cstdint>

#include <timemory/backends/threading.hpp>

#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#if(defined(ROCPROFSYS_USE_MPI_HEADERS) && ROCPROFSYS_USE_MPI_HEADERS > 0) ||            \
    (defined(ROCPROFSYS_USE_MPI) && ROCPROFSYS_USE_MPI > 0)
#    define ROCPROFSYS_MPI_OR_MPI_HEADERS_ENABLED 1
#else
#    define ROCPROFSYS_MPI_OR_MPI_HEADERS_ENABLED 0
#endif

//
//      Initialization routines
//
namespace rocprofsys::inline config
{
using signal_handler_t = void (*)(void);

// if arg is nullptr, returns current signal handler
// if arg is non-null, returns replaced signal handler
signal_handler_t set_signal_handler(signal_handler_t);

bool
settings_are_configured() ROCPROFSYS_HOT;

void
configure_settings(bool _init = true);

/**
 * @brief Whether AI NIC sampling runs, and the WARNING to log when the user's settings
 * contradict each other.
 */
struct ainic_switch
{
    bool                       enabled = false;
    std::optional<std::string> warning;
};

/**
 * @brief Resolve ROCPROFSYS_USE_AINIC against ROCPROFSYS_SAMPLING_AINICS.
 *
 * Each argument is empty unless the user set that setting, in the environment or in a
 * config file. A switch the user set decides. Otherwise a NIC list the user set turns
 * sampling on, unless the list is "none" or "off". An OFF switch with a NIC list, and an
 * ON switch with a list that selects no NIC, each give a warning.
 */
[[nodiscard]] ainic_switch
resolve_ainic_switch(std::optional<bool>             use_ainic,
                     std::optional<std::string_view> sampling_ainics);

/// Applies resolve_ainic_switch() to ROCPROFSYS_USE_AINIC.
void
configure_ainic_settings(const std::shared_ptr<settings>&);

void
configure_mode_settings(const std::shared_ptr<settings>&);

void
configure_signal_handler(const std::shared_ptr<settings>&);

void
configure_disabled_settings(const std::shared_ptr<settings>&);

int
get_sampling_overflow_signal();

int
get_sampling_realtime_signal();

int
get_sampling_cputime_signal();

std::set<int>
get_sampling_signals(std::int64_t _tid = 0);

void
finalize();

void
handle_deprecated_setting(const std::string& _old, const std::string& _new,
                          int _verbose = 0);

void
print_banner(std::ostream& _os = std::cerr);

void
print_settings(
    std::ostream&                                                                _os,
    std::function<bool(const std::string_view&, const std::set<std::string>&)>&& _filter);

void
print_settings_json(std::ostream& _output_stream);

void
print_settings(bool include_env = true);

std::string&
get_exe_name();

std::string&
get_exe_realpath();

template <typename Tp>
bool
set_setting_value(const std::string& _name, Tp&& _v,
                  settings::update_type _upd = settings::update_type::user)
{
    auto* _instance = tim::settings::instance();
    if(!_instance)
    {
        return false;
    }

    auto const _setting = _instance->find(_name);
    if(_setting == _instance->end())
    {
        return false;
    }
    if(!_setting->second)
    {
        return false;
    }

    auto const& itr      = _setting->second;
    auto const  _old_upd = itr->get_updated_type();

    auto const _success = itr->set(std::forward<Tp>(_v), _upd);
    if(!_success)
    {
        itr->set_updated(_old_upd);
    }

    return _success;
}

template <typename Tp>
bool
set_default_setting_value(const std::string& _name, Tp&& _v)
{
    auto* _instance = tim::settings::instance();
    if(!_instance)
    {
        return false;
    }

    auto const _setting = _instance->find(_name);
    if(_setting == _instance->end())
    {
        return false;
    }
    if(!_setting->second)
    {
        return false;
    }

    if(_setting->second->get_config_updated() || _setting->second->get_environ_updated())
    {
        return false;
    }
    return _setting->second->set(std::forward<Tp>(_v));
}

template <typename Tp>
std::optional<Tp>
get_setting_value(const std::string& _name)
{
    auto* _instance = tim::settings::instance();
    if(!_instance)
    {
        return std::nullopt;
    }

    auto const _setting = _instance->find(_name);
    if(_setting == _instance->end() || !_setting->second)
    {
        return std::optional<Tp>{};
    }

    auto&& _ret = _setting->second->get<Tp>();
    return _ret.first ? std::optional<Tp>{ _ret.second } : std::optional<Tp>{};
}

//
//      User-configurable settings
//
state::process::Mode
get_mode();

bool&
is_binary_rewrite();

bool
get_debug_env() ROCPROFSYS_HOT;

bool
get_debug_init();

bool
get_debug_finalize();

bool
get_debug() ROCPROFSYS_HOT;

bool
get_debug_sampling() ROCPROFSYS_HOT;

int
get_verbose_env() ROCPROFSYS_HOT;

int
get_verbose() ROCPROFSYS_HOT;

bool&
get_use_timemory() ROCPROFSYS_HOT;

bool&
get_use_causal() ROCPROFSYS_HOT;

bool
get_use_amd_smi() ROCPROFSYS_HOT;

bool
get_use_hipfile() ROCPROFSYS_HOT;

/// AI NIC sampling switch, after configure_ainic_settings(); false without AI NIC
/// support.
bool
get_use_ainic() ROCPROFSYS_HOT;

bool&
get_use_sampling() ROCPROFSYS_HOT;

bool&
get_use_process_sampling() ROCPROFSYS_HOT;

bool&
get_use_pid();

bool&
get_use_mpip();

bool&
get_use_ucx();

bool&
get_use_shmem();

bool
get_use_kokkosp_kernel_logger();

bool
get_use_vaapi_tracing();

bool
get_use_ompt();

bool
get_group_by_queue();

bool
get_use_code_coverage();

bool
get_sampling_keep_internal();

bool
get_use_rcclp();

size_t
get_perfetto_shmem_size_hint();

size_t
get_perfetto_buffer_size();

std::uint32_t
get_perfetto_flush_period();

bool
get_perfetto_combined_traces();

std::string
get_perfetto_fill_policy();

bool
get_perfetto_annotations() ROCPROFSYS_HOT;

std::string&
get_perfetto_backend();

// make this visible so rocprof-sys-avail can call it
std::string
get_perfetto_output_filename();

std::string
get_trace_region();

double
get_sampling_freq();

double
get_sampling_cputime_freq();

double
get_sampling_realtime_freq();

double
get_sampling_overflow_freq();

double
get_sampling_delay();

double
get_sampling_cputime_delay();

double
get_sampling_realtime_delay();

double
get_sampling_duration();

std::string
get_sampling_cpus();

std::string
get_cpu_metrics();

std::set<std::int64_t>
get_sampling_cputime_tids();

std::set<std::int64_t>
get_sampling_realtime_tids();

std::set<std::int64_t>
get_sampling_overflow_tids();

bool
get_sampling_include_inlines();

size_t
get_num_threads_hint();

size_t
get_sampling_allocator_size();

double
get_process_sampling_freq();

double
get_process_sampling_duration();

std::string
get_sampling_gpus();

std::string
get_gpu_perf_counters();

std::vector<std::string>
get_rocm_counter_events();

/// @brief Event names the user listed in ROCPROFSYS_PAPI_EVENTS, in order; empty when the
/// setting is empty. Event names contain ':', so only ',', ';' and whitespace separate.
std::vector<std::string>
get_papi_events();

/// @brief ROCPROFSYS_PAPI_MULTIPLEXING
bool
get_papi_multiplexing();

bool
get_trace_thread_locks();

bool
get_trace_thread_rwlocks();

bool
get_trace_thread_spin_locks();

bool
get_trace_thread_barriers();

bool
get_trace_thread_join();

bool
get_use_tmp_files();

int
get_kill_delay();

[[nodiscard]] std::optional<std::uint64_t>
get_mpi_rank_from_env();

[[nodiscard]] std::optional<std::uint64_t>
get_mpi_world_size_from_env();

[[nodiscard]] std::string
get_output_process_suffix();

namespace output_filtering
{
bool
is_file_output_enabled_for_current_mpi_rank();

bool
is_log_output_enabled_for_current_mpi_rank();

#if ROCPROFSYS_MPI_OR_MPI_HEADERS_ENABLED
// Pure decision core for MPI rank-based output filtering, exposed for unit
// testing. See full documentation at the definition in config.cpp.
bool
rank_passes_filter(std::optional<std::uint64_t> current_rank,
                   std::optional<std::uint64_t> world_size,
                   std::string                  enabled_ranks_str);
#endif
}  // namespace output_filtering

std::string
get_tmpdir();

std::string
get_database_absolute_path(std::string_view database_name, std::string_view tag);

void
reset_database_path_memo();

void
refresh_output_format_settings();

std::string
get_output_absolute_path(std::string_view basename, std::string_view extension,
                         std::string_view tag, std::string_view dir);

std::string
get_perfetto_output_filename_with_suffix(std::string_view suffix = "");

std::string
get_ump_absolute_path();

bool&
get_use_rocpd() ROCPROFSYS_HOT;

bool&
get_use_unified_memory_profiling() ROCPROFSYS_HOT;

bool
get_use_perfetto() ROCPROFSYS_HOT;

struct tmp_file
{
    tmp_file(std::string);
    ~tmp_file();

    bool open(int, int);
    bool open(std::ios::openmode = std::ios::binary | std::ios::in | std::ios::out);
    bool flush();
    bool close();
    bool remove();

    /// Creates the file and its parent directories if absent. Logs and returns
    /// false on failure.
    bool touch() const;

    explicit operator bool() const;

    std::string  filename;
    std::fstream stream;
    int          fd = -1;

private:
    pid_t m_pid = getpid();
};

std::shared_ptr<tmp_file>
get_tmp_file(std::string _basename, std::string _ext = "dat");

state::process::CausalBackend
get_causal_backend();

state::process::CausalMode
get_causal_mode();

bool
get_causal_end_to_end();

std::vector<std::int64_t>
get_causal_fixed_speedup();

std::string
get_causal_output_filename();

std::vector<std::string>
get_causal_binary_scope();

std::vector<std::string>
get_causal_source_scope();

std::vector<std::string>
get_causal_function_scope();

std::vector<std::string>
get_causal_binary_exclude();

std::vector<std::string>
get_causal_source_exclude();

std::vector<std::string>
get_causal_function_exclude();
}  // namespace rocprofsys::inline config
