// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/callstack/lifecycle.hpp"
#include "backends/posix/backend.hpp"
#include "common/clocks.hpp"
#include "common/static_object.hpp"
#include "logger/debug.hpp"
#include "services/callstack/display_name.hpp"
#include "services/callstack/sampler.hpp"
#include "services/callstack/types.hpp"
#include "services/threads/thread_registry.hpp"

#include <fmt/format.h>

#include <cstdint>
#include <memory>
#include <new>
#include <stdexcept>
#include <utility>

namespace rocprofsys::services::callstack
{
namespace
{
// The process's one sampler, made by the first setup() and started again by any later
// one. It is never destroyed, not even at process exit: a thread that ends then still
// calls it through the thread registry. The registry holds its subscribers by weak_ptr,
// hence the shared_ptr. pause() and resume() run on other threads only after the first
// setup(): the control session that calls them subscribes after it.
using sampler_object = common::static_object<std::shared_ptr<sampler>>;

// The sampler, null before the first setup().
[[nodiscard]] sampler*
get_sampler()
{
    const auto* owner = sampler_object::get();
    return owner == nullptr ? nullptr : owner->get();
}

// Set before the sampler is made, so it is valid whenever resume() finds a sampler. A
// plain function pointer: like the sampler it is still there at process exit, which a
// stored std::function would not be.
on_resume_fn g_on_resume = nullptr;

using posix = backends::posix::backend;

// The process that the sampler runs in, set by setup().
posix::pid_type g_owner_pid = 0;
}  // namespace

void
setup(double sample_freq_hz, sink_fn sink, on_resume_fn on_resume, on_attach_fn on_attach)
{
    auto* instance = get_sampler();
    if(instance == nullptr)
    {
        g_on_resume        = on_resume;
        auto cfg           = sampler::config{};
        cfg.sample_freq_hz = sample_freq_hz;
        cfg.sink           = std::move(sink);
        cfg.on_attach      = std::move(on_attach);
        auto const owner   = std::make_shared<sampler>(std::move(cfg));
        sampler_object::construct(common::do_not_destroy{}, owner);
        instance = owner.get();
        // The registry tells the sampler which threads to sample: the application
        // threads that start from now on, and the main thread, which registers after
        // setup(). Until start() the sampler ignores the calls, also those that
        // subscribe() makes for the threads already listed.
        threads::get_thread_registry().subscribe(owner);
    }
    g_owner_pid = posix::current_pid();
    instance->start();
    LOG_INFO("{}: sampling wall time (signal trigger) at {} Hz", k_display_name,
             sample_freq_hz);
}

void
pause() noexcept
{
    if(auto* instance = get_sampler())
    {
        instance->pause();
    }
}

void
resume()
{
    auto* instance = get_sampler();
    if(instance == nullptr)
    {
        return;
    }
    if(instance->is_paused())
    {
        // Taken before re-arming, so every sample after the resume is later than this.
        auto const resume_ns = clocks::timeline::now_ns();
        g_on_resume(resume_ns);
    }
    instance->resume();
}

void
stop()
{
    auto* instance = get_sampler();
    if(instance == nullptr)
    {
        return;
    }
    // A child made by the clone system call or by _Fork() runs no fork handlers, so it
    // gets here with the state of its parent. The worker does not exist in it: a join
    // would never return.
    if(posix::current_pid() != g_owner_pid)
    {
        postfork_child();
        return;
    }
    // stop() runs inside finalization (atexit, a destructor or the C API), where an
    // escaping exception ends the process and loses the whole trace. A sink error here
    // costs only the last samples. A std::logic_error is a bug and passes through.
    try
    {
        instance->stop();
    } catch(const std::runtime_error& e)
    {
        LOG_ERROR("{}: flushing the last samples failed, they are lost: {}",
                  k_display_name, e.what());
    } catch(const std::bad_alloc& e)
    {
        LOG_ERROR("{}: flushing the last samples failed, they are lost: {}",
                  k_display_name, e.what());
    }
}

void
post_process()
{
    const auto* instance = get_sampler();
    if(instance == nullptr)
    {
        return;
    }

    auto const lost    = instance->lost_samples();
    auto const summary = fmt::format(
        "{}: {} samples on {} threads; {} lost to a full signal ring, "
        "{} internal errors, {} failed attaches",
        k_display_name, instance->total_samples(), instance->attached_threads(), lost,
        instance->streaming_internal_errors(), instance->failed_attaches());
    // This line is the only report of lost samples.
    if(lost > 0)
    {
        LOG_WARNING("{}", summary);
    }
    else
    {
        LOG_INFO("{}", summary);
    }

    auto const stats = instance->final_stream_stats();
    auto const snapshots =
        stats.full_snapshots + stats.delta_snapshots + stats.repeat_snapshots;
    if(snapshots > 0)
    {
        LOG_INFO(
            "{}: {} raw snapshots for post-processing: {} full, {} delta, {} repeat; "
            "{} bytes, {:.1f} per snapshot",
            k_display_name, snapshots, stats.full_snapshots, stats.delta_snapshots,
            stats.repeat_snapshots, stats.snapshot_bytes,
            static_cast<double>(stats.snapshot_bytes) / static_cast<double>(snapshots));
    }

    if(instance->worker_failed())
    {
        LOG_WARNING("{}: the sampler's worker thread failed; later samples are missing",
                    k_display_name);
    }
}

void
postfork_child() noexcept
{
    if(auto* instance = get_sampler())
    {
        instance->on_child_fork();
    }
}
}  // namespace rocprofsys::services::callstack
