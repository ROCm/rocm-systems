/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "async.h"
#include "context.h"
#include "thread-pool.h"

#include <functional>
#include <gmock/gmock.h>
#include <memory>

namespace hipFile {

struct MAsyncMonitor : AsyncMonitor {
    ContextOverride<AsyncMonitor> co;
    MAsyncMonitor() : AsyncMonitor{std::make_unique<ThreadPool>(1)}, co{this}
    {
        // Offloaded work runs inline by default, so a test sees its result as soon as the host function
        // returns. A test that needs it to run later sets its own expectation.
        EXPECT_CALL(*this, runTask).Times(::testing::AnyNumber()).WillRepeatedly([](auto task) { task(); });
    }
    MOCK_METHOD(void, addOp, (std::shared_ptr<AsyncOp> op), (override));
    MOCK_METHOD(void, completeOp, (AsyncOp * op), (override));
    MOCK_METHOD(void, runTask, (std::function<void()> task), (override));
};

}
