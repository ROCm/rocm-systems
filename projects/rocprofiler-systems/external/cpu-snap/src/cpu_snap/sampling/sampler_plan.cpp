#include "cpu_snap/sampling/sampler_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include <unistd.h>

#include <csignal>

#include "cpu_snap/core/frame_limits.hpp"
#include "cpu_snap/error.hpp"

namespace cpu_snap::sampling::internal
{

namespace
{

void
validate_config(const sampler::config& cfg)
{
    if(!cfg.streaming.sink)
    {
        throw config_error(
            "sampler: streaming.sink is mandatory (use core::memory_sink for a "
            "bounded in-memory capture)");
    }
    if(cfg.perf.callchain_depth == 0)
    {
        throw config_error("callchain_depth must be > 0");
    }
    if(cfg.perf.callchain_depth > core::k_max_callchain_depth)
    {
        throw config_error("callchain_depth exceeds core::k_max_callchain_depth");
    }
}

int
signal_number(const sampler::config& cfg) noexcept
{
    return SIGRTMIN + static_cast<int>(cfg.signal.signal_rt_offset);
}

void
validate_signal_config(const sampler::config& cfg)
{
    if(cfg.signal.sample_freq_hz == 0)
    {
        throw config_error("signal.sample_freq_hz must be > 0");
    }
    if(cfg.signal.stack_snapshot_bytes == 0 ||
       (cfg.signal.stack_snapshot_bytes & 7U) != 0)
    {
        throw config_error(
            "signal.stack_snapshot_bytes must be a non-zero multiple of 8");
    }
    if(cfg.signal.ring_capacity < 2)
    {
        throw config_error("signal.ring_capacity must be >= 2");
    }
    const int signal_no = signal_number(cfg);
    if(signal_no < SIGRTMIN || signal_no > SIGRTMAX)
    {
        throw config_error(
            "signal.signal_rt_offset resolves outside [SIGRTMIN, SIGRTMAX]");
    }
}

}  // namespace

triggers::signal::backend::config
make_signal_config(const sampler::config& cfg) noexcept
{
    return triggers::signal::backend::config{
        .freq_hz              = cfg.signal.sample_freq_hz,
        .signal_no            = signal_number(cfg),
        .stack_snapshot_bytes = cfg.signal.stack_snapshot_bytes,
        .callchain_depth      = cfg.perf.callchain_depth,
        .ring_capacity        = static_cast<std::size_t>(cfg.signal.ring_capacity),
        .start_delay_ns       = cfg.signal.start_delay_ns,
        .clock                = cfg.clock,
    };
}

resolved_plan
resolve_plan(sampler::config cfg, bool trigger_injected)
{
    validate_config(cfg);
    // dwarf is the only unwinder; auto_best resolves to it.
    const bool unwind_was_auto = cfg.perf.unwind == unwind_mode::auto_best;
    cfg.perf.unwind            = unwind_mode::dwarf;
    if(!trigger_injected)
    {
        validate_signal_config(cfg);
    }
    return resolved_plan{ std::move(cfg), unwind_was_auto };
}

}  // namespace cpu_snap::sampling::internal
