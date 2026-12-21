// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/// Call-stack sampling with cpu-snap (ROCPROFSYS_USE_EXPERIMENTAL_CALLSTACK_SAMPLER). The
/// process has one sampler; its encoded stream goes into the trace cache and is decoded
/// in post-processing.
namespace rocprofsys::cpu_snap
{
/**
 * @brief Creates the sampler from the settings and starts it.
 *
 * Call after trace-cache storage has started: the sampler stores its data there.
 * @throws std::runtime_error When cpu-snap cannot sample, e.g. the application already
 *         handles cpu-snap's real-time signal (a std::system_error for a failed system
 *         call).
 * @throws std::invalid_argument When the sampling frequency rounds to 0 Hz.
 */
void
setup();

/// Pauses sampling; no-op without a running sampler. Callable from any thread.
void
pause() noexcept;

/// Resumes sampling; no-op without a running sampler. Callable from any thread. When
/// the sampler was paused, records the resume time in the trace-cache metadata registry.
void
resume();

/// Stops sampling and flushes the remaining data into the trace cache. Call before
/// the trace cache shuts down. A sink error while flushing is logged, and the last
/// samples are lost.
void
stop();

/// Logs the statistics of the sampler's last run. Call after stop().
void
post_process();

/// Drops the sampler state that a forked child inherits: the parent's worker thread,
/// timers and rings. Call in the child after fork(), after the signal backend's own
/// pthread_atfork(child) handler; no-op without a sampler.
void
postfork_child() noexcept;
}  // namespace rocprofsys::cpu_snap
