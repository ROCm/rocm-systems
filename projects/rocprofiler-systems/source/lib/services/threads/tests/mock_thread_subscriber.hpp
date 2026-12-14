// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "services/threads/internal_thread_list.hpp"
#include "services/threads/thread_subscriber_interface.hpp"

#include <gmock/gmock.h>

namespace rocprofsys::services::threads::tests
{
class mock_thread_subscriber : public thread_subscriber_interface
{
public:
    MOCK_METHOD(void, register_thread, (pid_type), (override));
    MOCK_METHOD(void, unregister_thread, (pid_type), (noexcept, override));
};
}  // namespace rocprofsys::services::threads::tests
