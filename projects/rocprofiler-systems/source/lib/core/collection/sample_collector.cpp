// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/collection/sample_collector.hpp"
#include "common/clocks.hpp"
#include "core/collection/fork_gate.hpp"
#include "core/collection/sink_interface.hpp"
#include "core/collection/source_interface.hpp"
#include "logger/debug.hpp"

#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace rocprofsys::collection
{
template <typename Fn>
bool
sample_collector::guarded(const source_interface& source, std::string_view step,
                          Fn&& func)
{
    try
    {
        std::forward<Fn>(func)();
        return true;
    } catch(const std::exception& error)
    {
        LOG_ERROR("collection: source '{}' {} failed: {}", source.name(), step,
                  error.what());
    } catch(...)
    {
        LOG_ERROR("collection: source '{}' {} failed: unknown exception", source.name(),
                  step);
    }
    return false;
}

sample_collector::sample_collector(sink_interface& out)
: m_sink(out)
{}

sample_collector::~sample_collector()
{
    try
    {
        stop();
    } catch(...)
    {
        LOG_ERROR("collection: stopping the sources failed");
    }
}

void
sample_collector::add_source(std::unique_ptr<source_interface> source)
{
    if(!source)
    {
        throw std::invalid_argument("collection: add_source() needs a source");
    }
    const fork_gate::poll_pass pass{ m_gate, fork_gate::poll_pass::k_wait };
    const std::lock_guard      lock(m_mutex);
    if(m_stopped)
    {
        throw std::logic_error("collection: add_source() after stop()");
    }
    if(m_paused)
    {
        static_cast<void>(guarded(*source, "pause", [&source] { source->pause(); }));
    }
    m_entries.push_back(std::make_unique<entry>(entry{ .source = std::move(source) }));
}

void
sample_collector::start()
{
    std::vector<entry*> pending;
    std::unique_lock    lock(m_mutex);
    for(const auto& item : m_entries)
    {
        if(item->status == state::created)
        {
            pending.push_back(item.get());
        }
    }
    lock.unlock();

    for(auto* item : pending)
    {
        const state status = launch(*item);
        lock.lock();
        item->status = status;
        lock.unlock();
    }
}

std::vector<sample_collector::entry*>
sample_collector::take_active()
{
    m_stopped = true;
    std::vector<entry*> active;
    for(const auto& item : m_entries)
    {
        if(item->status == state::running || item->status == state::failed)
        {
            active.push_back(item.get());
        }
        item->status = state::stopped;
    }
    return active;
}

sample_collector::state
sample_collector::launch(entry& item)
{
    // connect() may hold the registry write lock and start() creates a thread; a child
    // forked then would inherit the lock held
    const fork_gate::poll_pass pass{ m_gate, fork_gate::poll_pass::k_wait };
    auto&                      source    = *item.source;
    bool                       connected = false;
    if(!guarded(source, "connect", [&] { connected = source.connect(m_sink); }))
    {
        return state::failed;
    }
    if(!connected)
    {
        return state::stopped;
    }
    if(!guarded(source, "start", [&source] { source.start(); }))
    {
        return state::failed;
    }
    return state::running;
}

std::vector<source_interface*>
sample_collector::sources()
{
    const std::lock_guard          lock(m_mutex);
    std::vector<source_interface*> result;
    result.reserve(m_entries.size());
    for(const auto& item : m_entries)
    {
        result.push_back(item->source.get());
    }
    return result;
}

void
sample_collector::pause()
{
    const std::lock_guard lock(m_mutex);
    if(m_paused)
    {
        return;
    }
    m_paused = true;
    for(const auto& item : m_entries)
    {
        auto& source = *item->source;
        static_cast<void>(guarded(source, "pause", [&source] { source.pause(); }));
    }
    // Record the pause time after sources are paused, so ticks in flight see this
    // timestamp and know they are inside the gap.
    m_paused_at = clocks::timeline::now_ns();
}

void
sample_collector::resume()
{
    const std::lock_guard lock(m_mutex);
    if(!m_paused)
    {
        return;
    }
    m_paused = false;
    m_sink.write_gap(m_paused_at);
    for(const auto& item : m_entries)
    {
        auto& source = *item->source;
        static_cast<void>(guarded(source, "resume", [&source] { source.resume(); }));
    }
}

void
sample_collector::before_fork()
{
    // First: from here on m_entries cannot grow, so after_fork() reaches the same
    // sources
    m_gate.begin_fork();
    for(auto* source : sources())
    {
        static_cast<void>(
            guarded(*source, "before_fork", [source] { source->before_fork(); }));
    }
}

void
sample_collector::after_fork()
{
    for(auto* source : sources())
    {
        static_cast<void>(
            guarded(*source, "after_fork", [source] { source->after_fork(); }));
    }
    m_gate.end_fork();
}

void
sample_collector::stop()
{
    std::unique_lock    lock(m_mutex);
    const auto          active     = take_active();
    const bool          was_paused = std::exchange(m_paused, false);
    const std::uint64_t paused_at  = m_paused_at;
    lock.unlock();

    for(auto* item : active)
    {
        auto& source = *item->source;
        static_cast<void>(guarded(source, "stop", [&source] { source.stop(); }));
    }
    if(was_paused)
    {
        m_sink.write_gap(paused_at);
    }
}
}  // namespace rocprofsys::collection
