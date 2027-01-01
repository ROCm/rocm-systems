// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "library/causal/components/causal_gotcha.hpp"
#include "core/config.hpp"
#include "library/causal/components/blocking_gotcha.hpp"
#include "library/causal/components/unblocking_gotcha.hpp"

#include <timemory/operations.hpp>
#include <timemory/storage/definition.hpp>  // IWYU pragma: keep
#include <timemory/variadic.hpp>
#include <timemory/variadic/lightweight_tuple.hpp>

#include <array>
#include <vector>

namespace rocprofsys::causal::component
{
namespace
{
using bundle_t = tim::lightweight_tuple<blocking_gotcha_t, unblocking_gotcha_t>;

auto&
get_bundle()
{
    static auto _v = std::unique_ptr<bundle_t>{};
    if(!_v)
    {
        _v = std::make_unique<bundle_t>("causal_gotcha");
    }
    return _v;
}

const auto&
sampling_signals()
{
    static auto const _v = get_sampling_signals();
    return _v;
}

bool is_configured = false;
}  // namespace

//--------------------------------------------------------------------------------------//

void
causal_gotcha::configure()
{
    if(!is_configured)
    {
        blocking_gotcha::configure();
        unblocking_gotcha::configure();
        is_configured = true;
    }
}

void
causal_gotcha::shutdown()
{
    if(is_configured)
    {
        blocking_gotcha::shutdown();
        unblocking_gotcha::shutdown();
        is_configured = false;
    }
}

void
causal_gotcha::start()
{
    configure();
    get_bundle()->start();
}

void
causal_gotcha::stop()
{
    get_bundle()->stop();
    shutdown();
}

void
causal_gotcha::remove_signals(sigset_t* _set)
{
    for(auto const _sig : sampling_signals())
    {
        if(sigismember(_set, _sig) != 0)
        {
            sigdelset(_set, _sig);
        }
    }

    if(sigismember(_set, SIGSEGV) != 0)
    {
        sigdelset(_set, SIGSEGV);
    }

    if(sigismember(_set, SIGABRT) != 0)
    {
        sigdelset(_set, SIGABRT);
    }
}
}  // namespace rocprofsys::causal::component
