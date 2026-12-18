// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <rocprofiler-sdk/buffer_tracing.h>
#include <rocprofiler-sdk/experimental/registration.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include "../common/defines.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

#include <unistd.h>

// This source is built as two independent DSOs. The startup variant must never receive attachment
// callbacks; the attachment variant must configure once and receive one attach/detach pair.
namespace
{
auto configure_count                 = std::atomic<int>{0};
auto initialize_count                = std::atomic<int>{0};
auto attach_attempt_count            = std::atomic<int>{0};
auto attach_failure_injected         = std::atomic<bool>{false};
auto attach_count                    = std::atomic<int>{0};
auto detach_count                    = std::atomic<int>{0};
auto dispatch_count                  = std::atomic<uint64_t>{0};
auto first_attach_context_was_active = std::atomic<bool>{false};
auto context_id                      = rocprofiler_context_id_t{};
auto buffer_id                       = rocprofiler_buffer_id_t{};

void
buffer_callback(rocprofiler_context_id_t,
                rocprofiler_buffer_id_t,
                rocprofiler_record_header_t** headers,
                size_t                        num_headers,
                void*,
                uint64_t)
{
    for(size_t i = 0; i < num_headers; ++i)
    {
        if(headers[i] != nullptr && headers[i]->category == ROCPROFILER_BUFFER_CATEGORY_TRACING &&
           headers[i]->kind == ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH)
            ++dispatch_count;
    }
}

int
tool_initialize(rocprofiler_client_finalize_t, void*)
{
    ++initialize_count;
    // Deliberately start the context here. First attachment must preserve initializer-started
    // contexts instead of stopping them before tool_attach.
    if(rocprofiler_create_context(&context_id) != ROCPROFILER_STATUS_SUCCESS ||
       rocprofiler_create_buffer(context_id,
                                 4096,
                                 2048,
                                 ROCPROFILER_BUFFER_POLICY_LOSSLESS,
                                 buffer_callback,
                                 nullptr,
                                 &buffer_id) != ROCPROFILER_STATUS_SUCCESS ||
       rocprofiler_configure_buffer_tracing_service(
           context_id, ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH, nullptr, 0, buffer_id) !=
           ROCPROFILER_STATUS_SUCCESS ||
       rocprofiler_start_context(context_id) != ROCPROFILER_STATUS_SUCCESS)
        return -1;
    return 0;
}

void
tool_finalize(void*)
{
    // CTest treats the failure text as authoritative, so callback routing and first-attach context
    // state remain test assertions even though a tool finalizer cannot change process exit status.
#if defined(ROCPROFILER_TEST_STARTUP_TOOL) || defined(ROCPROFILER_TEST_ROLLBACK_TOOL) ||           \
    defined(ROCPROFILER_TEST_CALLBACK_FAILURE_TOOL)
    constexpr auto expected_attach_count = 0;
#elif defined(ROCPROFILER_TEST_REATTACH_FAILURE_TOOL)
    constexpr auto expected_attach_count         = 2;
#else
    constexpr auto expected_attach_count         = 1;
#endif
#if defined(ROCPROFILER_TEST_STARTUP_TOOL) || defined(ROCPROFILER_TEST_ROLLBACK_TOOL)
    constexpr auto expected_attach_attempt_count = 0;
#elif defined(ROCPROFILER_TEST_REATTACH_FAILURE_TOOL)
    constexpr auto expected_attach_attempt_count = 3;
#else
    constexpr auto expected_attach_attempt_count = 1;
#endif
    if(configure_count.load() != 1 || initialize_count.load() != 1 ||
       attach_attempt_count.load() != expected_attach_attempt_count ||
       attach_count.load() != expected_attach_count ||
       detach_count.load() != expected_attach_count ||
       (expected_attach_attempt_count > 0 && !first_attach_context_was_active.load()))
    {
        std::fprintf(stderr,
                     "Minimal attachment tool FAILED: configure=%d initialize=%d "
                     "attach_attempt=%d attach=%d detach=%d first_attach_context_was_active=%d\n",
                     configure_count.load(),
                     initialize_count.load(),
                     attach_attempt_count.load(),
                     attach_count.load(),
                     detach_count.load(),
                     static_cast<int>(first_attach_context_was_active.load()));
        return;
    }
    std::printf("Minimal attachment tool PASSED\n");
}

int
tool_attach(rocprofiler_client_detach_t,
            rocprofiler_context_id_t* contexts,
            uint64_t                  num_contexts,
            void*)
{
    if(num_contexts != 1 || contexts == nullptr || contexts[0].handle != context_id.handle)
        return -1;

    auto is_active = 0;
    if(rocprofiler_context_is_active(contexts[0], &is_active) != ROCPROFILER_STATUS_SUCCESS)
        return -1;
    // Reattachment may need to restart a detached context, but the first callback must observe the
    // state established by tool_initialize.
    auto attempt = attach_attempt_count.fetch_add(1);
    if(attempt == 0) first_attach_context_was_active.store(is_active != 0);
#if defined(ROCPROFILER_TEST_CALLBACK_FAILURE_TOOL) ||                                             \
    defined(ROCPROFILER_TEST_REATTACH_FAILURE_TOOL)
    if(std::getenv("ROCPROFILER_TEST_ATTACH_FAIL_ONCE") && !attach_failure_injected.exchange(true))
        return -1;
#endif
    if(is_active == 0 && rocprofiler_start_context(contexts[0]) != ROCPROFILER_STATUS_SUCCESS)
        return -1;

    ++attach_count;
    return 0;
}

void
tool_detach(void*)
{
    ++detach_count;

    const auto* entered_path = std::getenv("ROCPROFILER_TEST_DETACH_ENTERED");
    const auto* release_path = std::getenv("ROCPROFILER_TEST_DETACH_RELEASE");
    if(entered_path == nullptr || release_path == nullptr) return;

    // Hold tool_detach open while the target dispatches through its startup client. This catches
    // process-wide detach state that would temporarily suppress unrelated clients.
    if(auto* file = std::fopen(entered_path, "w"))
        std::fclose(file);
    else
        return;

    while(access(release_path, F_OK) != 0)
        std::this_thread::sleep_for(std::chrono::milliseconds{10});
}
}  // namespace

extern "C" ROCPROFILER_EXPORT rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t, const char*, uint32_t, rocprofiler_client_id_t* client_id);

extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t, const char*, uint32_t, rocprofiler_client_id_t* client_id)
{
    ++configure_count;
#if defined(ROCPROFILER_TEST_STARTUP_TOOL)
    client_id->name = "minimal-startup-tool";
#elif defined(ROCPROFILER_TEST_ROLLBACK_TOOL)
    client_id->name                              = "minimal-rollback-tool";
#elif defined(ROCPROFILER_TEST_CALLBACK_SUCCESS_TOOL)
    client_id->name                              = "minimal-callback-success-tool";
#elif defined(ROCPROFILER_TEST_CALLBACK_FAILURE_TOOL)
    client_id->name = "minimal-callback-failure-tool";
#elif defined(ROCPROFILER_TEST_REATTACH_FAILURE_TOOL)
    client_id->name = "minimal-reattach-failure-tool";
#else
    client_id->name = "minimal-attachment-tool";
#endif
    static auto result = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t),
        tool_initialize,
        tool_finalize,
        nullptr,
    };
    return &result;
}

extern "C" ROCPROFILER_EXPORT rocprofiler_tool_configure_attach_result_t*
rocprofiler_configure_attach(uint32_t, const char*, uint32_t, rocprofiler_client_id_t*);

extern "C" rocprofiler_tool_configure_attach_result_t*
rocprofiler_configure_attach(uint32_t, const char*, uint32_t, rocprofiler_client_id_t*)
{
    static auto result = rocprofiler_tool_configure_attach_result_t{
        sizeof(rocprofiler_tool_configure_attach_result_t),
        tool_attach,
        tool_detach,
        nullptr,
    };
    return &result;
}

extern "C" ROCPROFILER_EXPORT uint64_t
rocprofiler_test_dispatch_count();

extern "C" uint64_t
rocprofiler_test_dispatch_count()
{
    // Flush before each phase assertion so exact deltas do not depend on buffer delivery timing.
    if(buffer_id.handle != 0) rocprofiler_flush_buffer(buffer_id);
    return dispatch_count.load();
}
