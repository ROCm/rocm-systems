// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/collection/sink_interface.hpp"

#include <string_view>

namespace rocprofsys::collection
{
/** A source of counter samples (CPU, GPU, NIC, hipFile, GPU perf counters). How it gets
 * its data (a poll thread, a callback, a signal) is its own business: it only writes
 * samples to the sink it was connected to.
 *
 * Threads: connect(), start() and stop() are called by the owner, never concurrently.
 * pause(), resume(), before_fork() and after_fork() may be called from any thread at any
 * time between construction and destruction, also from a thread of the source itself. */
class source_interface
{
public:
    virtual ~source_interface() = default;

    /** At most 10 characters: a thread of the source is named "omni.<name>". */
    [[nodiscard]] virtual std::string_view name() const noexcept = 0;

    /** Once, before start(): keeps the sink, enumerates the devices and registers one
     * schema per device that has columns.
     * @return false when no device has a column; the source then holds nothing and is
     * never started */
    [[nodiscard]] virtual bool connect(sink_interface& out) = 0;

    /** Begins writing samples. A source paused before start() starts paused. */
    virtual void start() = 0;

    /** No sample is written until resume(). Never waits for a sample in progress. */
    virtual void pause()  = 0;
    virtual void resume() = 0;

    /** Returns when no read or write of the source is in progress; none begins until
     * after_fork(). Called before fork(), so the child does not inherit a lock held by
     * a read in progress. Calls nest. */
    virtual void before_fork() = 0;
    /** Ends one before_fork(). */
    virtual void after_fork() = 0;

    /** Ends the delivery of samples, then drops the devices and the provider. Called on
     * a thread of the source itself (a read that finalizes the process), it only ends
     * the delivery. Also valid on a source that was never started. */
    virtual void stop() = 0;
};
}  // namespace rocprofsys::collection
