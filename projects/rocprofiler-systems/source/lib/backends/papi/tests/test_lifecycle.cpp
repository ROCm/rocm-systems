// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// backend<fake_wrapper> initialization, thread registration and shutdown.

#include "backends/papi/types.hpp"
#include "fake_posix.hpp"
#include "fake_wrapper.hpp"
#include "test_support.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

namespace
{
using rocprofsys::backends::papi::counter_values;
using namespace rocprofsys::backends::papi::testing;

TEST(papi_backend, uninitialized_papi_is_initialized_once_with_threads)
{
    const fake_papi papi;
    const auto      backend = papi.make_backend();

    EXPECT_EQ(papi.state.library_init_calls, 1);
    EXPECT_EQ(papi.state.thread_init_calls, 1);
    EXPECT_TRUE(papi.state.library_initialized);
    EXPECT_TRUE(papi.state.threads_initialized);
}

TEST(papi_backend, thread_id_callback_given_to_papi_returns_the_posix_thread_id)
{
    const fake_papi papi;
    const auto      backend = papi.make_backend();

    ASSERT_NE(papi.state.id_function, nullptr);
    EXPECT_EQ(papi.state.id_function(),
              static_cast<unsigned long>(fake_posix::k_thread_id));
}

TEST(papi_backend, papi_initialized_elsewhere_only_gets_thread_support)
{
    const fake_papi papi;
    papi.state.library_initialized = true;

    const auto backend = papi.make_backend();

    EXPECT_EQ(papi.state.library_init_calls, 0);
    EXPECT_EQ(papi.state.thread_init_calls, 1);
    EXPECT_TRUE(papi.state.library_initialized);
    EXPECT_TRUE(papi.state.threads_initialized);
}

TEST(papi_backend, papi_initialized_with_threads_is_left_alone)
{
    const fake_papi papi;
    papi.state.library_initialized = true;
    papi.state.threads_initialized = true;

    const auto backend = papi.make_backend();

    EXPECT_EQ(papi.state.library_init_calls, 0);
    EXPECT_EQ(papi.state.thread_init_calls, 0);
    EXPECT_TRUE(papi.state.library_initialized);
    EXPECT_TRUE(papi.state.threads_initialized);
}

TEST(papi_backend, abandoned_backend_makes_no_call_when_destroyed)
{
    const fake_papi papi;
    {
        auto backend = papi.make_backend();
        backend.abandon();
    }

    EXPECT_EQ(papi.state.shutdown_calls, 0);
}

TEST(papi_backend, library_init_failure_throws)
{
    const fake_papi papi;
    papi.state.library_init_succeeds = false;

    EXPECT_THROW(static_cast<void>(papi.make_backend()), std::runtime_error);
    EXPECT_EQ(papi.state.thread_init_calls, 0);
}

TEST(papi_backend, thread_init_failure_throws)
{
    const fake_papi papi;
    papi.state.thread_init_result = k_system_error;

    EXPECT_THROW(static_cast<void>(papi.make_backend()), std::runtime_error);
}

TEST(papi_backend, calling_thread_is_registered_and_unregistered_on_request)
{
    const auto papi    = papi_with_components();
    const auto backend = papi.make_backend();

    backend.register_calling_thread();
    EXPECT_EQ(papi.state.register_thread_calls, 1);
    backend.unregister_calling_thread();
    EXPECT_EQ(papi.state.unregister_thread_calls, 1);
}

TEST(papi_backend, read_failure_returns_false_without_throwing)
{
    const auto papi        = papi_with_components();
    const auto backend     = papi.make_backend();
    const int  event_set   = backend.start_process_set({ "net:::lo:rx:byte" });
    papi.state.read_result = k_system_error;

    counter_values values = {};
    static_assert(noexcept(backend.read(event_set, values)), "read is signal-safe");
    EXPECT_FALSE(backend.read(event_set, values));
}

TEST(papi_backend, destructor_shuts_papi_down_when_the_backend_initialized_it)
{
    const fake_papi papi;
    {
        const auto backend = papi.make_backend();
        EXPECT_EQ(papi.state.shutdown_calls, 0);
    }

    EXPECT_EQ(papi.state.shutdown_calls, 1);
}

TEST(papi_backend, destructor_leaves_papi_running_when_it_was_initialized_elsewhere)
{
    const fake_papi papi;
    papi.state.library_initialized = true;
    papi.state.threads_initialized = true;
    {
        const auto backend = papi.make_backend();
    }

    EXPECT_EQ(papi.state.shutdown_calls, 0);
}

TEST(papi_backend, thread_init_failure_after_own_library_init_shuts_papi_down)
{
    const fake_papi papi;
    papi.state.thread_init_result = k_system_error;

    EXPECT_THROW(static_cast<void>(papi.make_backend()), std::runtime_error);

    EXPECT_EQ(papi.state.shutdown_calls, 1);
}

}  // namespace
