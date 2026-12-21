/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "context.h"
#include "hip.h"
#include "hipfile-warnings.h"

#include <atomic>
#include <gtest/gtest.h>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace hipFile;

// Put tests inside the macros to suppress the global constructor
// warnings
HIPFILE_WARN_NO_GLOBAL_CTOR_OFF

TEST(HipFileContext, get_default_context)
{
    Hip *hip = Context<Hip>::get();
    ASSERT_NE(hip, nullptr);
}

TEST(HipFileContext, override_works_and_is_reverted_on_destruction)
{
    Hip *orig_context = Context<Hip>::get();
    {
        Hip                  hip;
        ContextOverride<Hip> ho(&hip);
        Hip                 *hip_context = Context<Hip>::get();
        ASSERT_EQ(&hip, hip_context);
    }
    Hip *hip_context = Context<Hip>::get();
    ASSERT_EQ(orig_context, hip_context);
}

TEST(HipFileContext, default_is_set_when_override_called_before_get)
{
    Hip *override_context;
    {
        Hip                  hip;
        ContextOverride<Hip> ho(&hip);
        override_context = Context<Hip>::get();
    }
    Hip *context = Context<Hip>::get();
    ASSERT_NE(override_context, context);
    ASSERT_NE(context, nullptr);
}

TEST(HipFileContext, context_throws_on_second_override)
{
    Hip                  hip;
    ContextOverride<Hip> ho(&hip);
    Hip                  hip2;
    ASSERT_THROW(ContextOverride<Hip> ho2(&hip2), std::runtime_error);
}

// get() takes no lock, so threads reading the context while a test installs
// and removes an override must only ever see the default or the override.
// Runs under the sanitizers.
TEST(HipFileContext, get_is_safe_during_override_and_restore)
{
    Hip *const        default_context{Context<Hip>::get()};
    Hip               hip;
    std::atomic<bool> stop{false};
    std::atomic<bool> only_expected{true};

    std::vector<std::thread> readers{};
    for (int t{}; t < 4; ++t) {
        readers.emplace_back([&] {
            while (!stop.load(std::memory_order_relaxed)) {
                const Hip *const seen{Context<Hip>::get()};
                if (seen != default_context && seen != &hip) {
                    only_expected.store(false, std::memory_order_relaxed);
                }
            }
        });
    }
    for (int i{}; i < 1000; ++i) {
        ContextOverride<Hip> ho(&hip);
        ASSERT_EQ(&hip, Context<Hip>::get());
    }
    stop.store(true, std::memory_order_relaxed);
    for (auto &reader : readers) {
        reader.join();
    }

    EXPECT_TRUE(only_expected.load());
    EXPECT_EQ(default_context, Context<Hip>::get());
}

HIPFILE_WARN_NO_GLOBAL_CTOR_ON
