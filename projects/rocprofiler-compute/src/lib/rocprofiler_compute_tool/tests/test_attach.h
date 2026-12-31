// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#pragma once

#if __has_include(<rocprofiler-sdk/experimental/registration.h>)

#    include "mocks.h"
#    include "rocprofiler_compute_tool.h"

#    include <gtest/gtest.h>
#    include <rocprofiler-sdk/experimental/registration.h>

#    include <memory>
#    include <string>
#    include <string_view>

/// Calls the tool like the SDK does in an attach.
class TestAttach : public ::testing::Test
{
protected:
    void SetUp() override;
    void TearDown() override;

    /// Does everything that the SDK does before it calls tool_attach.
    void load_tool();
    int  attach();
    /// Stops the contexts and then calls tool_detach, like the SDK does.
    void detach();
    void exit_application();
    void record_dispatch(uint64_t dispatch_id);
    /// Dispatches a kernel and returns whether the tool collects counters for it.
    bool dispatch_collects_counters(uint64_t kernel_id);
    bool all_contexts_active();

    rocprofiler_compute_tool::tool_data_t& tool_data();
    static std::string output_file(std::string_view output_path, std::string_view suffix);
    static std::string counters_file(std::string_view output_path);

    std::shared_ptr<MockInputParameters>   m_input_parameters;
    std::shared_ptr<MockSdkWrapper>        m_sdk_wrapper;
    std::shared_ptr<RecordingOutputWriter> m_writer;

    rocprofiler_client_id_t                     m_client_id{};
    rocprofiler_tool_configure_result_t*        m_cfg        = nullptr;
    rocprofiler_tool_configure_attach_result_t* m_attach_cfg = nullptr;
};

#endif
