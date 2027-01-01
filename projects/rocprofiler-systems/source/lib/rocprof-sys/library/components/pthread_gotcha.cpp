// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "library/components/pthread_gotcha.hpp"
#include "core/config.hpp"
#include "core/utility.hpp"
#include "library/components/pthread_create_gotcha.hpp"
#include "library/components/pthread_mutex_gotcha.hpp"
#include "library/components/pthread_mutex_gotcha_policy.hpp"
#include "library/runtime.hpp"
#include "library/thread_data.hpp"

#include <timemory/operations/types/stop.hpp>
#include <timemory/storage/definition.hpp>  // IWYU pragma: keep
#include <timemory/variadic/definition.hpp>
#include <timemory/variadic/lightweight_tuple.hpp>

#include <pthread.h>

#include <array>
#include <vector>

namespace tim::operation
{
template <>
struct stop<rocprofsys::component::pthread_create_gotcha_t>
{
    using type = rocprofsys::component::pthread_create_gotcha_t;

    template <typename... Args>
    explicit stop(type&, Args&&...)
    {}

    template <typename... Args>
    void operator()(type&, Args&&...)
    {}
};
}  // namespace tim::operation

namespace rocprofsys
{
namespace
{
using bundle_t = tim::lightweight_tuple<component::pthread_create_gotcha_t,
                                        component::pthread_mutex_gotcha_t>;

auto&
get_bundle()
{
    static auto _v = std::unique_ptr<bundle_t>{};
    if(!_v)
    {
        _v = std::make_unique<bundle_t>("pthread_gotcha");
    }
    return _v;
}

bool is_configured = false;
}  // namespace

//--------------------------------------------------------------------------------------//

void
pthread_gotcha::configure()
{
    if(!is_configured)
    {
        ::rocprofsys::component::pthread_create_gotcha::configure();
        ::rocprofsys::default_pthread_mutex_policy::component_t::configure();
        is_configured = true;
    }
}

void
pthread_gotcha::shutdown()
{
    if(is_configured)
    {
        ::rocprofsys::default_pthread_mutex_policy::component_t::shutdown();
        ::rocprofsys::component::pthread_create_gotcha::shutdown();
        is_configured = false;
    }
}

void
pthread_gotcha::start()
{
    configure();
    get_bundle()->start();
}

void
pthread_gotcha::stop()
{
    get_bundle()->stop();
}

void
pthread_gotcha::pause()
{
    ::rocprofsys::default_pthread_mutex_policy::component_t::pause();
    ::rocprofsys::component::pthread_create_gotcha::pause();
}

void
pthread_gotcha::resume()
{
    ::rocprofsys::default_pthread_mutex_policy::component_t::resume();
    ::rocprofsys::component::pthread_create_gotcha::resume();
}

std::set<pthread_gotcha::native_handle_t>
pthread_gotcha::get_native_handles()
{
    return ::rocprofsys::component::pthread_create_gotcha::get_native_handles();
}
}  // namespace rocprofsys
