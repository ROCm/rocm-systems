// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "services/callstack/types.hpp"

#include <cstdint>

/// Call-stack sampling (ROCPROFSYS_USE_EXPERIMENTAL_CALLSTACK_SAMPLER). The process has
/// one sampler. It samples wall time with the signal trigger: per-thread POSIX timers and
/// a real-time signal. Its encoded stream goes to the sink of setup() and is unwound in
/// post-processing.
namespace rocprofsys::services::callstack
{
/// Told the time of a resume, in clocks::timeline nanoseconds.
using on_resume_fn = void (*)(std::uint64_t resume_ns);

/**
 * @brief Creates the sampler and starts it.
 *
 * Only the first call creates the sampler, with its arguments; a later one starts the
 * same sampler again. Call when @p sink can take data.
 *
 * @param sample_freq_hz Samples per second and thread.
 * @param sink Takes the encoded stream, see sink_fn.
 * @param on_resume Called by resume() when the sampler was paused.
 * @param on_attach Registers each thread to sample, see on_attach_fn.
 * @throws std::runtime_error When the sampler cannot sample, e.g. the application
 *         already handles its real-time signal (a std::system_error for a failed system
 *         call).
 * @throws std::invalid_argument When sample_freq_hz is not finite or is below 1e-9 Hz.
 */
void
setup(double sample_freq_hz, sink_fn sink, on_resume_fn on_resume,
      on_attach_fn on_attach);

/// Pauses sampling; no-op without a running sampler. Callable from any thread.
void
pause() noexcept;

/// Resumes sampling; no-op without a running sampler. Callable from any thread. When
/// the sampler was paused, passes the resume time to the on_resume of setup().
void
resume();

/// Stops sampling and flushes the remaining data into the sink. Call before the sink
/// shuts down. A sink error while flushing is logged, and the last samples are lost.
/// In a child process that inherited the running sampler, only does what
/// postfork_child() does.
void
stop();

/// Logs the statistics of the sampler's last run. Call after stop().
void
post_process();

/// Drops the sampler state that a forked child inherits: the parent's worker thread,
/// timers and rings. Call in the child after fork(); no-op without a sampler.
void
postfork_child() noexcept;
}  // namespace rocprofsys::services::callstack
