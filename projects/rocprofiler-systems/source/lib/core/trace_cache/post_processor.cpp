// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/trace_cache/post_processor.hpp"

#include "core/agent_manager.hpp"
#include "core/config.hpp"
#include "core/output/output_summary.hpp"
#include "core/perfetto/engine.hpp"
#include "core/state.hpp"
#include "core/trace_cache/cacheable.hpp"
#include "core/trace_cache/call_tree_output.hpp"
#include "core/trace_cache/callstack_decoder.hpp"
#include "core/trace_cache/metadata_registry.hpp"
#include "core/trace_cache/perfetto_processor.hpp"
#include "core/trace_cache/profiler_hub_policy.hpp"
#include "core/trace_cache/rocpd_processor.hpp"
#include "core/trace_cache/sample_processor.hpp"
#include "core/trace_cache/sampling_cpu_clock_processor.hpp"
#include "core/trace_cache/storage_parser_alias.hpp"
#include "core/trace_cache/unified_memory_processor.hpp"
#include "core/trace_cache/wall_clock_processor.hpp"
#include "library/runtime.hpp"
#include "logger/debug.hpp"

#include <fmt/format.h>
#include <profiler-hub/cpp/writer.hpp>

#include <sched.h>
#include <sys/stat.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace rocprofsys::trace_cache
{
namespace
{

std::uint64_t
file_size_or_zero(const std::string& path) noexcept
{
    struct stat st
    {};
    if(::stat(path.c_str(), &st) != 0)
    {
        return 0;
    }
    return static_cast<std::uint64_t>(st.st_size);
}

std::uint64_t
sum_storage_bytes(const std::vector<std::shared_ptr<data::processor_config_t>>& configs)
{
    std::uint64_t total = 0;
    for(const auto& cfg : configs)
    {
        total += file_size_or_zero(
            utility::get_buffered_storage_filename(cfg->_ppid, cfg->_pid));
    }
    return total;
}

void
publish_process_metadata(const std::shared_ptr<data::processor_config_t>& config)
{
    if(!config->_metadata_registry)
    {
        return;
    }

    auto process_info = config->_metadata_registry->get_process_info();
    output::registry::instance().record_process(
        output::process_metadata{ .pid     = process_info.pid,
                                  .ppid    = process_info.ppid,
                                  .command = std::move(process_info.command) });
}

[[nodiscard]] std::string
generate_rocpd_output_path(pid_t pid)
{
    return get_database_absolute_path("rocpd", std::to_string(pid));
}

[[nodiscard]] std::unique_ptr<::profiler_hub::writer_t>
make_rocpd_writer(const std::string& db_output_path)
{
    // Remove any existing database file so the writer starts from a clean
    // in-memory state. This handles multiple rocprofsys_init/finalize cycles
    // in the same process (e.g. with ROCPROFSYS_USE_PID=OFF) where successive
    // sessions would otherwise find the file left by the previous session and
    // fail with "Database already initialized!".
    if(std::filesystem::exists(db_output_path))
    {
        LOG_WARNING("rocpd output file already exists and will be overwritten: {}. "
                    "Previous profiling data in that file will be lost. "
                    "Set ROCPROFSYS_USE_PID=ON to give each session a unique path.",
                    db_output_path);
        std::filesystem::remove(db_output_path);
    }

    return std::make_unique<::profiler_hub::writer_t>(db_output_path);
}

[[nodiscard]] data::processor_storage_t
configure_processors(const std::shared_ptr<sample_processor_t>&       _coordinator,
                     const std::shared_ptr<data::processor_config_t>& _config,
                     const data::enabled_formats_t&                   _formats,
                     bool _cached_perfetto_active)
{
    data::processor_storage_t storage;
    auto const                callstack_skipped_module_prefixes =
        get_callstack_skipped_module_prefixes();
    if(_formats.is_rocpd_enabled())
    {
        auto db_output_path = generate_rocpd_output_path(_config->_pid);
        auto writer         = make_rocpd_writer(db_output_path);
        storage.rocpd_processor =
            std::make_shared<rocpd_processor_t<profiler_hub_policy>>(
                _config->_metadata_registry, _config->_agent_manager,
                rocpd_output{ .path = std::move(db_output_path), .pid = _config->_pid },
                std::move(writer), callstack_skipped_module_prefixes);
        _coordinator->add_handler(storage.rocpd_processor);
    }
    if(_formats.is_perfetto_enabled() && _cached_perfetto_active)
    {
        storage.perfetto_processor = std::make_shared<perfetto_processor_t>(
            _config->_metadata_registry, _config->_agent_manager, _config->_pid,
            callstack_skipped_module_prefixes);
        _coordinator->add_handler(storage.perfetto_processor);
    }

    if(_formats.is_unified_memory_enabled())
    {
        storage.unified_memory_processor = std::make_shared<unified_memory_processor_t>(
            _config->_agent_manager, _config->_pid);
        _coordinator->add_handler(storage.unified_memory_processor);
        LOG_DEBUG("Unified memory processor enabled for PID {}", _config->_pid);
    }

    if(_formats.is_wall_clock_enabled())
    {
        auto const options = make_report_options(*_config, "wall_clock");
        if(options.has_output())
        {
            _coordinator->add_handler(std::make_shared<wall_clock_processor_t>(
                _config->_metadata_registry, _config->_agent_manager, _config->_pid,
                options));
        }
    }

    if(_formats.is_sampling_cpu_clock_enabled())
    {
        auto const options = make_report_options(*_config, "sampling_cpu_clock");
        if(options.has_output())
        {
            _coordinator->add_handler(std::make_shared<sampling_cpu_clock_processor_t>(
                _config->_pid, options, callstack_skipped_module_prefixes));
        }
    }

    return storage;
}

void
process_buffered_storage(const std::shared_ptr<data::processor_config_t>& _config,
                         const std::string&             _storage_filename,
                         const data::enabled_formats_t& _formats,
                         progress::progress_callback    _progress_cb,
                         bool                           _cached_perfetto_active)
{
    LOG_DEBUG("Processing buffered storage: {} for pid={}", _storage_filename,
              _config->_pid);

    publish_process_metadata(_config);

    auto const _coordinator = std::make_shared<sample_processor_t>();
    // storage keeps the concrete processors reachable (the coordinator shares
    // ownership of them as sample_processor_interface).
    [[maybe_unused]] auto const storage =
        configure_processors(_coordinator, _config, _formats, _cached_perfetto_active);
    storage_parser_t _parser(_storage_filename);

    // perfetto_processor_t::prepare_for_processing primes the thread_local
    // emitting pid on this parser thread. Today std::thread instances are not
    // reused across configs, so the TLS dies with the thread. If a future
    // thread-pool migration reuses worker threads, this guard ensures the TLS
    // does not carry into the next task.
    struct tls_reset_guard
    {
        ~tls_reset_guard() { core::set_emitting_pid(-1); }
    } _tls_guard;

    _coordinator->prepare_for_processing();
    try
    {
        _parser.load(_coordinator, std::move(_progress_cb));
        LOG_TRACE("Successfully loaded buffered storage: {}", _storage_filename);
    } catch(const std::invalid_argument& exp)
    {
        LOG_WARNING("Invalid record in buffered storage {}: {}", _storage_filename,
                    exp.what());
    } catch(const std::runtime_error& exp)
    {
        LOG_WARNING("Error parsing buffered storage {}: {}", _storage_filename,
                    exp.what());
    }
    _coordinator->finalize_processing();

    LOG_DEBUG("Finished processing buffered storage: {}", _storage_filename);
}
}  // namespace

post_processor::post_processor(progress::tracker& tracker) noexcept
: m_tracker(tracker)
{}

void
post_processor::enable_cached_perfetto() noexcept
{
    m_cached_perfetto_active = true;
}

void
post_processor::process(
    const std::vector<std::shared_ptr<data::processor_config_t>>& configs,
    const data::enabled_formats_t&                                formats)
{
    if(formats.has_sequential_formats())
    {
        run_sequential(configs, formats.get_sequential_formats());
    }
    if(formats.has_parallel_formats())
    {
        run_multithreaded(configs, formats.get_parallel_formats());
    }
}

void
post_processor::run_sequential(
    const std::vector<std::shared_ptr<data::processor_config_t>>& configs,
    const data::enabled_formats_t&                                formats)
{
    LOG_DEBUG("Starting sequential processing with {} configs", configs.size());
    for(const auto& cfg : configs)
    {
        LOG_TRACE("Processing config for pid={}", cfg->_pid);
        const auto _filename =
            utility::get_buffered_storage_filename(cfg->_ppid, cfg->_pid);
        auto const _progress_cb = m_tracker.begin(
            fmt::format("Generating trace-cache output for process [{}]", cfg->_pid),
            file_size_or_zero(_filename));
        process_buffered_storage(cfg, _filename, formats, _progress_cb,
                                 m_cached_perfetto_active);
    }
    LOG_DEBUG("Sequential processing completed");
}

void
post_processor::run_multithreaded(
    const std::vector<std::shared_ptr<data::processor_config_t>>& configs,
    const data::enabled_formats_t&                                formats)
{
    LOG_DEBUG("Starting multithreaded processing with {} configs", configs.size());
    ROCPROFSYS_SCOPED_SAMPLING_ON_CHILD_THREADS(false);

    auto _progress_cb = m_tracker.begin(
        fmt::format("Generating {} output", formats.names()), sum_storage_bytes(configs));

    // Bound concurrency to hardware_concurrency so processing hundreds of
    // pids does not oversubscribe the scheduler and degrade total
    // throughput. Process in batches that fit the bound.
    const auto hw         = std::thread::hardware_concurrency();
    const auto max_active = (hw > 0) ? static_cast<std::size_t>(hw) : std::size_t{ 1 };

    auto const spawn_for_config =
        [this, &formats,
         &_progress_cb](const std::shared_ptr<data::processor_config_t>& cfg) {
            LOG_TRACE("Spawning processing thread for pid={}", cfg->_pid);
            return std::thread{ [this, cfg, &formats, _progress_cb] {
                const auto thread_state_guard =
                    state::thread::scoped(state::thread::Internal);

                const auto _filename =
                    utility::get_buffered_storage_filename(cfg->_ppid, cfg->_pid);
                process_buffered_storage(cfg, _filename, formats, _progress_cb,
                                         m_cached_perfetto_active);
            } };
        };

    for(std::size_t batch_start = 0; batch_start < configs.size();
        batch_start += max_active)
    {
        const auto batch_end = std::min(batch_start + max_active, configs.size());
        std::vector<std::thread> processing_threads;
        processing_threads.reserve(batch_end - batch_start);
        for(auto i = batch_start; i < batch_end; ++i)
        {
            processing_threads.emplace_back(spawn_for_config(configs[i]));
        }
        for(auto& thread : processing_threads)
        {
            thread.join();
        }
    }
    LOG_DEBUG("Multithreaded processing completed");
}

std::vector<std::shared_ptr<data::processor_config_t>>
post_processor::make_configs(const data::mapped_cache_files_t& cache_files,
                             const pid_t&                      root_pid)
{
    constexpr size_t ROOT_PROCESS_INCREMENT = 1;

    std::vector<std::shared_ptr<data::processor_config_t>> configs;
    configs.reserve(cache_files.size() + ROOT_PROCESS_INCREMENT);

    for(const auto& [pid, files] : cache_files)
    {
        if(files.empty())
        {
            continue;
        }

        std::vector<std::shared_ptr<agent>> _agents;
        auto const _metadata = std::make_shared<metadata_registry>();
        _metadata->load_from_file(files.metadata, _agents);

        auto const _agent_manager = std::make_shared<agent_manager>(_agents);

        configs.push_back(std::make_shared<data::processor_config_t>(
            pid, root_pid, _metadata, _agent_manager));
    }
    return configs;
}

}  // namespace rocprofsys::trace_cache
