// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#pragma once

#include "mocks.h"
#include "pc_sample_writer.h"

#include <gtest/gtest.h>

#include <string>
#include <vector>

class TestPcSampleWriter : public ::testing::Test
{
protected:
    std::string format();

    std::vector<rocprofiler_compute_tool::pc_sample_record_t> m_samples;
    MockSdkWrapper                                            m_sdk_wrapper;
};
