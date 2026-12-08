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
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "lib/rocprofiler-sdk/kernel_replay/local_context.hpp"
#include "lib/rocprofiler-sdk/agent.hpp"
#include "lib/rocprofiler-sdk/context/context.hpp"
#include "lib/rocprofiler-sdk/context/correlation_id.hpp"
#include "lib/rocprofiler-sdk/counters/tests/hsa_tables.hpp"
#include "lib/rocprofiler-sdk/hsa/agent_cache.hpp"
#include "lib/rocprofiler-sdk/hsa/hsa.hpp"
#include "lib/rocprofiler-sdk/hsa/queue.hpp"
#include "lib/rocprofiler-sdk/hsa/queue_controller.hpp"
#include "lib/rocprofiler-sdk/registration.hpp"
#include "lib/rocprofiler-sdk/thread_trace/core.hpp"

#include <rocprofiler-sdk/experimental/thread_trace.h>
#include <rocprofiler-sdk/fwd.h>

#include <gtest/gtest.h>
#include <hsa/hsa.h>
#include <hsa/hsa_api_trace.h>

#include <algorithm>
#include <atomic>

using namespace rocprofiler::counters::test_constants;
using namespace rocprofiler;

namespace
{
class FakeQueue : public hsa::Queue
{
public:
    FakeQueue(const hsa::AgentCache& a, rocprofiler_queue_id_t id)
    : hsa::Queue(a, get_api_table())
    , _agent(a)
    , _id(id)
    {}
    const hsa::AgentCache& get_agent() const final { return _agent; }
    rocprofiler_queue_id_t get_id() const final { return _id; }

    ~FakeQueue() override = default;

private:
    const hsa::AgentCache& _agent;
    rocprofiler_queue_id_t _id = {};
};

}  // namespace

namespace rocprofiler
{
void
test_init();  // att_packet_test.cpp
}

namespace
{
rocprofiler_thread_trace_control_flags_t
counting_dispatch_cb(rocprofiler_agent_id_t,
                     rocprofiler_queue_id_t,
                     rocprofiler_async_correlation_id_t,
                     rocprofiler_kernel_id_t,
                     rocprofiler_dispatch_id_t,
                     void* userdata,
                     rocprofiler_user_data_t*)
{
    static_cast<std::atomic<int>*>(userdata)->fetch_add(1);
    return ROCPROFILER_THREAD_TRACE_CONTROL_NONE;
}

void
check_local_dispatch_override(bool enable)
{
    ASSERT_EQ(hsa_init(), HSA_STATUS_SUCCESS);
    test_init();
    registration::init_logging();
    registration::set_init_status(-1);

    const auto& agents = hsa::get_queue_controller()->get_supported_agents();
    auto        agent  = std::find_if(agents.begin(), agents.end(), [](const auto& entry) {
        auto* gpu = entry.second.get_rocp_agent();
        return gpu && gpu->runtime_visibility.hsa;
    });
    if(agent == agents.end()) GTEST_SKIP() << "no HSA-visible GPU";

    context::push_client(1);
    rocprofiler_context_id_t id{};
    auto                     status = rocprofiler_create_context(&id);
    context::pop_client(1);
    ASSERT_EQ(status, ROCPROFILER_STATUS_SUCCESS);
    std::atomic<int> hits{0};
    ASSERT_EQ(rocprofiler_configure_dispatch_thread_trace_service(
                  id,
                  agent->second.get_rocp_agent()->id,
                  nullptr,
                  0,
                  counting_dispatch_cb,
                  [](rocprofiler_thread_trace_shader_data_t, rocprofiler_user_data_t) {},
                  &hits),
              ROCPROFILER_STATUS_SUCCESS);
    auto& service = *context::get_mutable_registered_context(id)->thread_trace;
    service.resource_init();
    ASSERT_EQ(rocprofiler_start_context(id), ROCPROFILER_STATUS_SUCCESS);
    rocprofiler_kernel_dispatch_info_t info{};
    info.agent_id  = agent->second.get_rocp_agent()->id;
    info.queue_id  = {.handle = 1};
    info.kernel_id = info.dispatch_id = 1;
    rocprofiler_user_data_t data{};
    auto                    dispatch = [&] {
        hits.store(0);
        thread_trace::ThreadTraceService::pre_kernel_call(info, &data, nullptr);
        return hits.load();
    };
    ASSERT_EQ(dispatch(), 1);
    {
        auto                                        active = context::get_active_contexts();
        kernel_replay::scoped_local_context_control loop{active};
        kernel_replay::set_toggles_armed(true);
        EXPECT_EQ(enable ? kernel_replay::replay_local_enable_context(id)
                         : kernel_replay::replay_local_disable_context(id),
                  ROCPROFILER_STATUS_SUCCESS);
        kernel_replay::set_toggles_armed(false);
        EXPECT_EQ(dispatch(), enable ? 1 : 0);
    }
    EXPECT_EQ(dispatch(), 1);
    EXPECT_EQ(rocprofiler_stop_context(id), ROCPROFILER_STATUS_SUCCESS);
    service.resource_deinit();
}
}  // namespace

TEST(thread_trace, local_context_override_skips_pre_kernel_call)
{
    check_local_dispatch_override(false);
}

TEST(thread_trace, local_context_override_forced_on_still_invokes_dispatch_cb)
{
    check_local_dispatch_override(true);
}

TEST(thread_trace, resource_deinit_does_not_release_foreign_serialization_owner)
{
    ASSERT_EQ(hsa_init(), HSA_STATUS_SUCCESS);
    test_init();

    auto* controller = hsa::get_queue_controller();
    ASSERT_NE(controller, nullptr);
    ASSERT_FALSE(controller->get_supported_agents().empty());

    const auto& agent = controller->get_supported_agents().begin()->second;
    ASSERT_NE(agent.get_rocp_agent(), nullptr);

    FakeQueue queue{agent, {.handle = 9}};
    controller->serializer(&queue);

    thread_trace::ThreadTraceService tracer{{}, thread_trace::trace_kind::dispatch};

    controller->enable_serialization();
    ASSERT_EQ(tracer.add_agent(agent.get_rocp_agent()->id, {}), ROCPROFILER_STATUS_SUCCESS);
    ASSERT_EQ(tracer.claim_agents(), ROCPROFILER_STATUS_SUCCESS);
    tracer.stop_context();
    tracer.resource_deinit();

    EXPECT_TRUE(controller->is_serialization_enabled(agent.get_rocp_agent()->id))
        << "resource_deinit must not release another owner's serialization hold";

    controller->disable_serialization();
    EXPECT_FALSE(controller->is_serialization_enabled(agent.get_rocp_agent()->id));
}
