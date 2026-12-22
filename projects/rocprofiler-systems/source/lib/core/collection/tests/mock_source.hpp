// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/collection/sink_interface.hpp"
#include "core/collection/source_interface.hpp"

#include <gmock/gmock.h>

#include <string_view>

namespace rocprofsys::collection::testing
{
class mock_source : public source_interface
{
public:
    MOCK_METHOD(std::string_view, name, (), (const, noexcept, override));
    MOCK_METHOD(bool, connect, (sink_interface & out), (override));
    MOCK_METHOD(void, start, (), (override));
    MOCK_METHOD(void, pause, (), (override));
    MOCK_METHOD(void, resume, (), (override));
    MOCK_METHOD(void, before_fork, (), (override));
    MOCK_METHOD(void, after_fork, (), (override));
    MOCK_METHOD(void, stop, (), (override));
};
}  // namespace rocprofsys::collection::testing
