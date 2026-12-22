// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/collection/source_options.hpp"

#include <memory>

namespace rocprofsys::collection
{
class source_interface;
}  // namespace rocprofsys::collection

namespace rocprofsys::services::papi_counter
{
class service_interface;
}  // namespace rocprofsys::services::papi_counter

namespace rocprofsys::process_sampler
{
/**
 * Adds a source that cannot exist when setup() runs (SDK perf counters). Started at once
 * when the sampler runs (paused if paused), by start() or the next setup() otherwise;
 * only once.
 */
void
add_source(std::unique_ptr<collection::source_interface> source);

/** The options every source of the sampler is built with: the polling interval, the
 * sampling duration and the set-up of a thread the source creates. */
[[nodiscard]] collection::source_options
make_source_options();

/** Gives the sampler the CPU HW counter service. It is kept for every later setup(),
 * so call it before the first one. A forked child abandons it. */
void
set_cpu_hw_counters(std::shared_ptr<services::papi_counter::service_interface> service);

/** (Re)builds the sampler with the default sources and the queued ones. Nothing is
 * sampled until start(). */
void
setup();

/** Connects and starts the sources. Called once the profiler is active; a no-op when
 * there is no sampler or it already runs. */
void
start();

/** Stops every source. Called on a poll thread (a source that exits the process), it
 * marks the sampler finalized, waits for the other sources' polls in flight and keeps
 * new ones from starting, without joining any thread. */
void
shutdown();

/** Destroys the sampler and its providers. A no-op on a poll thread. */
void
post_process();

/** Any thread; never waits for setup() or a poll. */
void
pause();

/** Any thread; never waits for setup() or a poll. */
void
resume();

/** Before fork(), any thread including a poll thread: waits for the running polls and
 * keeps new ones from starting until after_fork(). */
void
before_fork();

/** After fork() in the parent. No AMD SMI call. */
void
after_fork();

/** Forked child: abandons the whole state (its threads do not exist here) and starts a
 * fresh, idle one. No AMD SMI or provider call. */
void
postfork_child();
}  // namespace rocprofsys::process_sampler
