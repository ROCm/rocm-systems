// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "services/threads/internal_thread_list.hpp"
#include "services/threads/thread_observer_interface.hpp"

#include <gmock/gmock.h>

#include <span>

namespace rocprofsys::services::threads::tests
{
class mock_thread_observer : public thread_observer_interface
{
public:
    MOCK_METHOD(void, on_thread_started, (const thread_entry&), (override));
    MOCK_METHOD(void, on_thread_exited, (const thread_entry&), (override));
    MOCK_METHOD(void, on_scan_complete, (std::span<const pid_type>), (override));
};
}  // namespace rocprofsys::services::threads::tests
