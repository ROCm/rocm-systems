// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#pragma once

#include "marker_writer.h"
#include "sdk_callbacks.h"

#include <gtest/gtest.h>

#include <string>

class TestMarkerWriter : public ::testing::Test
{
protected:
    std::string format();

    static rocprofiler_compute_tool::marker_record_t make_record(uint64_t           correlation_id,
                                                                 const std::string& message);

    rocprofiler_compute_tool::tool_data_t m_tool_data;
};
