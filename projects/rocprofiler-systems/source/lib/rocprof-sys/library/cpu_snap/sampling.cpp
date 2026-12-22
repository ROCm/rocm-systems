// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "library/cpu_snap/sampling.hpp"
#include "common/clocks.hpp"
#include "common/env_vars.hpp"
#include "common/static_object.hpp"
#include "core/config.hpp"
#include "core/trace_cache/cache_manager.hpp"
#include "core/trace_cache/sample_type.hpp"
#include "library/cpu_snap/config.hpp"
#include "logger/debug.hpp"
#include "services/callstack/sampler.hpp"
#include "services/threads/thread_registry.hpp"

#include <fmt/format.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rocprofsys::cpu_snap
{
namespace
{
// The process's one sampler, made by the first setup() on the main thread and started
// again by any later one. It is never destroyed, not even at process exit: it is a
// subscriber of the thread registry, which keeps a pointer to it and has no way to
// unsubscribe. Before the first setup() sampler_object::get() is null. pause() and
// resume() run on other threads only after it: the control session that calls them
// subscribes after setup().
using sampler_object = common::static_object<services::callstack::sampler>;

// cpu-snap's sink, called on the sampler's worker thread and in its stop(). What it
// throws ends this process's stream: the worker logs it and stops draining, and the
// sampler's stop() passes it on to stop() below.
void
store_chunk(std::span<const std::byte> chunk)
{
    auto bytes = std::vector<std::uint8_t>(chunk.size());
    std::memcpy(bytes.data(), chunk.data(), chunk.size());
    trace_cache::get_buffer_storage().store(
        trace_cache::cpu_snap_sample{ std::move(bytes) });
}
}  // namespace

void
setup()
{
    auto const settings =
        sampler_settings{ .cputime = config::get_setting_value<bool>(
                                         std::string{ env_vars::SAMPLING_CPUTIME })
                                         .value_or(false),
                          .freq_hz = config::get_sampling_freq() };
    // Settings are read once per process (configure_settings()), so a later session
    // would build the same configuration.
    auto* sampler = sampler_object::get();
    if(sampler == nullptr)
    {
        auto cfg = make_sampler_config(settings);
        cfg.sink = &store_chunk;
        sampler  = sampler_object::construct(common::do_not_destroy{}, std::move(cfg));
        // The registry tells the sampler which threads to sample: the application
        // threads that start from now on, and the main thread, which registers after
        // setup(). Until start() the sampler ignores the calls.
        services::threads::get_thread_registry().subscribe(*sampler);
    }
    sampler->start();
    LOG_INFO("{}: sampling wall time (signal trigger) at {} Hz",
             services::callstack::k_cpu_snap_display_name, settings.freq_hz);
}

void
pause() noexcept
{
    if(auto* sampler = sampler_object::get())
    {
        sampler->pause();
    }
}

void
resume()
{
    auto* sampler = sampler_object::get();
    if(sampler == nullptr)
    {
        return;
    }
    if(sampler->is_paused())
    {
        // Taken before re-arming, so every sample after the resume is later than this.
        auto const resume_ns = clocks::timeline::now_ns();
        trace_cache::get_metadata_registry().add_sampling_resume(resume_ns);
    }
    sampler->resume();
}

void
stop()
{
    auto* sampler = sampler_object::get();
    if(sampler == nullptr)
    {
        return;
    }
    // stop() runs inside finalization (atexit, a destructor or the C API), where an
    // escaping exception ends the process and loses the whole trace. A sink error here
    // costs only the last samples. A std::logic_error is a bug and passes through.
    try
    {
        sampler->stop();
    } catch(const std::runtime_error& e)
    {
        LOG_ERROR("{}: flushing the last samples failed, they are lost: {}",
                  services::callstack::k_cpu_snap_display_name, e.what());
    } catch(const std::bad_alloc& e)
    {
        LOG_ERROR("{}: flushing the last samples failed, they are lost: {}",
                  services::callstack::k_cpu_snap_display_name, e.what());
    }
}

void
post_process()
{
    const auto* sampler = sampler_object::get();
    if(sampler == nullptr)
    {
        return;
    }

    auto const lost    = sampler->lost_samples();
    auto const dropped = sampler->streaming_dropped_samples();
    auto const summary = fmt::format(
        "{}: {} samples on {} threads; {} lost to a full signal ring, "
        "{} dropped by the pipeline, {} internal errors, {} failed attaches, "
        "{} unwound partly from live stack memory",
        services::callstack::k_cpu_snap_display_name, sampler->total_samples(),
        sampler->attached_threads(), lost, dropped, sampler->streaming_internal_errors(),
        sampler->failed_attaches(), sampler->unwinder_live_stack_samples());
    // This line is the only report of lost and dropped samples.
    if(lost > 0 || dropped > 0)
    {
        LOG_WARNING("{}", summary);
    }
    else
    {
        LOG_INFO("{}", summary);
    }

    auto const stats = sampler->final_stream_stats();
    auto const snapshots =
        stats.full_snapshots + stats.delta_snapshots + stats.repeat_snapshots;
    if(snapshots > 0)
    {
        LOG_INFO(
            "{}: {} raw snapshots for post-processing: {} full, {} delta, {} repeat; "
            "{} bytes, {:.1f} per snapshot",
            services::callstack::k_cpu_snap_display_name, snapshots, stats.full_snapshots,
            stats.delta_snapshots, stats.repeat_snapshots, stats.snapshot_bytes,
            static_cast<double>(stats.snapshot_bytes) / static_cast<double>(snapshots));
    }

    if(sampler->worker_failed())
    {
        LOG_WARNING("{}: the sampler's worker thread failed; later samples are missing",
                    services::callstack::k_cpu_snap_display_name);
    }
}

void
postfork_child() noexcept
{
    if(auto* sampler = sampler_object::get())
    {
        sampler->on_child_fork();
    }
}
}  // namespace rocprofsys::cpu_snap
