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

/// Drives the tool the way the SDK does when it attaches to a running application.
class TestAttach : public ::testing::Test
{
protected:
    void SetUp() override;
    void TearDown() override;

    void set_environment(const std::string& name, const std::string& value);
    /// Loads the tool into the application, up to but not including tool_attach.
    void load_tool();
    int  attach();
    /// Stops the contexts and then calls tool_detach, as the SDK does.
    void detach();
    void exit_application();
    void record_dispatch(uint64_t dispatch_id);
    /// Dispatches a kernel and returns whether the tool collects counters for it.
    bool dispatch_collects_counters(uint64_t kernel_id);

    rocprofiler_compute_tool::tool_data_t& tool_data();
    static std::string session_file(std::string_view output_path, std::string_view suffix);
    static std::string counters_file(std::string_view output_path);

    std::shared_ptr<FakeEnvironCache::values_t> m_environment;
    std::shared_ptr<MockSdkWrapper>             m_sdk_wrapper;
    std::shared_ptr<RecordingOutputWriter>      m_writer;

    rocprofiler_client_id_t                     m_client_id{};
    rocprofiler_tool_configure_result_t*        m_cfg        = nullptr;
    rocprofiler_tool_configure_attach_result_t* m_attach_cfg = nullptr;
};

struct changed_setting_t
{
    const char* test_name;
    const char* variable;
    const char* value;
};

class TestAttachRefusal
    : public TestAttach
    , public ::testing::WithParamInterface<changed_setting_t>
{
protected:
    void SetUp() override;
};

#endif
