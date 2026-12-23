// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "services/callstack/reader.hpp"
#include "services/callstack/records.hpp"
#include "services/callstack/snapshot_codec.hpp"

#include <gmock/gmock.h>

namespace rocprofsys::services::callstack
{

/// The handler of a reader.
class mock_record_handler : public record_handler_interface
{
public:
    MOCK_METHOD(void, on_snapshot, (const snapshot_record& record), (override));
    MOCK_METHOD(void, on_maps_init, (const maps_init_record& record), (override));
    MOCK_METHOD(void, on_maps_delta, (const maps_delta_record& record), (override));
};

}  // namespace rocprofsys::services::callstack
