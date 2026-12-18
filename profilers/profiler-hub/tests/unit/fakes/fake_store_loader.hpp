// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// A fake store_loader for the Kineto tests that need a store without a file. Plain C++:
// no zlib, no loader, so it builds with Kineto on and off.
//
// What a caller scripts (one fake_store_script_t per loader):
//   - store: the pytorch_store_t every load returns (a copy per call; the default is an
//     empty store);
//   - throws: a function that throws, run on every load after the polls (see
//     throws_runtime_error, throws_cancelled);
//   - polls: how many times load calls the cancel predicate before it returns or throws,
//     and, with cancel_at_poll, the poll (1-based) at which a true answer throws
//     operation_cancelled, as the real loader does.
//
// The order inside load is: record the call, poll, throw if scripted, return the store.
// Counters live in fake_store_stats_t, owned by a shared_ptr, so they can be read after
// the loader is gone.

#include "formats/pytorch/store_loader.hpp"
#include "sql_cancel.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace profiler_hub::test
{

struct fake_store_stats_t
{
    std::size_t              load_calls = 0;
    std::vector<std::string> paths;  // the path of each load, in order
    std::size_t              cancel_polls = 0;
    std::size_t empty_predicates          = 0;  // loads that got an empty std::function
};

struct fake_store_script_t
{
    pytorch::pytorch_store_t store;
    std::function<void()>    throws;
    std::size_t              polls          = 0;
    std::size_t              cancel_at_poll = 0;  // 0 = never throw on a true answer

    fake_store_script_t& returning(pytorch::pytorch_store_t s)
    {
        store = std::move(s);
        return *this;
    }
    fake_store_script_t& throwing(std::function<void()> f)
    {
        throws = std::move(f);
        return *this;
    }
    fake_store_script_t& polling(std::size_t n)
    {
        polls = n;
        return *this;
    }
    fake_store_script_t& cancelling_at_poll(std::size_t n)
    {
        cancel_at_poll = n;
        if(polls < n) polls = n;
        return *this;
    }
};

/** A script whose load throws std::runtime_error(@p what). */
[[nodiscard]] inline fake_store_script_t
throws_runtime_error(std::string what)
{
    fake_store_script_t script;
    script.throws = [what = std::move(what)] { throw std::runtime_error(what); };
    return script;
}

/** A script whose load throws operation_cancelled. */
[[nodiscard]] inline fake_store_script_t
throws_cancelled()
{
    fake_store_script_t script;
    script.throws = [] { throw operation_cancelled{}; };
    return script;
}

class fake_store_loader final : public pytorch::store_loader
{
public:
    fake_store_loader()
    : m_stats{ std::make_shared<fake_store_stats_t>() }
    {}

    explicit fake_store_loader(fake_store_script_t script)
    : m_script{ std::move(script) }
    , m_stats{ std::make_shared<fake_store_stats_t>() }
    {}

    [[nodiscard]] const std::shared_ptr<fake_store_stats_t>& stats() const
    {
        return m_stats;
    }

    [[nodiscard]] pytorch::pytorch_store_t load(
        const std::string&           path,
        const std::function<bool()>& cancelled) const override
    {
        ++m_stats->load_calls;
        m_stats->paths.push_back(path);
        if(!cancelled) ++m_stats->empty_predicates;
        for(std::size_t i = 1; i <= m_script.polls; ++i)
        {
            if(!cancelled) break;
            ++m_stats->cancel_polls;
            if(cancelled() && i == m_script.cancel_at_poll) throw operation_cancelled{};
        }
        if(m_script.throws) m_script.throws();
        return m_script.store;
    }

private:
    fake_store_script_t                 m_script;
    std::shared_ptr<fake_store_stats_t> m_stats;
};

}  // namespace profiler_hub::test
