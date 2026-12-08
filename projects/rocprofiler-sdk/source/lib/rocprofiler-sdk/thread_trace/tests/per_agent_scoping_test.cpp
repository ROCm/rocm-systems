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
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "lib/rocprofiler-sdk/agent.hpp"
#include "lib/rocprofiler-sdk/context/context.hpp"
#include "lib/rocprofiler-sdk/counters/tests/hsa_tables.hpp"
#include "lib/rocprofiler-sdk/hsa/agent_cache.hpp"
#include "lib/rocprofiler-sdk/hsa/queue.hpp"
#include "lib/rocprofiler-sdk/hsa/queue_controller.hpp"
#include "lib/rocprofiler-sdk/registration.hpp"
#include "lib/rocprofiler-sdk/thread_trace/core.hpp"
#include "lib/rocprofiler-sdk/thread_trace/queue_hooks.hpp"
#include "lib/rocprofiler-sdk/thread_trace/tests/shared_resources.hpp"

#include <rocprofiler-sdk/experimental/thread_trace.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <gtest/gtest.h>
#include <hsa/hsa.h>

using namespace rocprofiler::counters::test_constants;
using namespace rocprofiler;

namespace rocprofiler
{
namespace hsa
{
class PerAgentFakeQueue : public Queue
{
public:
    PerAgentFakeQueue(const AgentCache& a, rocprofiler_queue_id_t id)
    : Queue(a, get_api_table())
    , _agent(a)
    , _id(id)
    {}
    const AgentCache&      get_agent() const final { return _agent; };
    rocprofiler_queue_id_t get_id() const final { return _id; };

    ~PerAgentFakeQueue() override = default;

private:
    const AgentCache&      _agent;
    rocprofiler_queue_id_t _id = {};
};
}  // namespace hsa
}  // namespace rocprofiler

namespace
{
struct agent_pair
{
    const hsa::AgentCache* first  = nullptr;
    const hsa::AgentCache* second = nullptr;
};

void
test_init()
{
    static bool _initialized = false;
    if(_initialized) return;
    _initialized = true;
    thread_trace::test::register_resource_cleanup();

    HsaApiTable table;
    table.amd_ext_ = &get_ext_table();
    table.core_    = &get_api_table();
    agent::construct_agent_cache(&table);
    ASSERT_TRUE(hsa::get_queue_controller() != nullptr);
    hsa::get_queue_controller()->init(get_api_table(), get_ext_table());
    registration::init_logging();
    registration::set_init_status(-1);
    context::push_client(1);
}

agent_pair
get_two_agents()
{
    auto  result = agent_pair{};
    auto& agents = hsa::get_queue_controller()->get_supported_agents();
    for(const auto& [_, agent] : agents)
    {
        if(!agent.get_rocp_agent()) continue;
        if(!result.first)
            result.first = &agent;
        else if(!result.second)
            result.second = &agent;
        else
            break;
    }
    return result;
}

rocprofiler_thread_trace_control_flags_t
noop_dispatch_cb(rocprofiler_agent_id_t,
                 rocprofiler_queue_id_t,
                 rocprofiler_async_correlation_id_t,
                 rocprofiler_kernel_id_t,
                 rocprofiler_dispatch_id_t,
                 void*,
                 rocprofiler_user_data_t*)
{
    return ROCPROFILER_THREAD_TRACE_CONTROL_NONE;
}

void noop_shader_cb(rocprofiler_thread_trace_shader_data_t, rocprofiler_user_data_t) {}

rocprofiler_context_id_t
make_att_context(rocprofiler_agent_id_t agent_id, bool device_mode = false)
{
    auto ctx = rocprofiler_context_id_t{0};
    EXPECT_EQ(rocprofiler_create_context(&ctx), ROCPROFILER_STATUS_SUCCESS);
    if(device_mode)
        EXPECT_EQ(rocprofiler_configure_device_thread_trace_service(
                      ctx, agent_id, nullptr, 0, noop_shader_cb, {}),
                  ROCPROFILER_STATUS_SUCCESS);
    else
        EXPECT_EQ(rocprofiler_configure_dispatch_thread_trace_service(
                      ctx, agent_id, nullptr, 0, noop_dispatch_cb, noop_shader_cb, nullptr),
                  ROCPROFILER_STATUS_SUCCESS);
    return ctx;
}

TEST(thread_trace_per_agent, claims_match_configured_agents)
{
    ASSERT_EQ(hsa_init(), HSA_STATUS_SUCCESS);
    test_init();

    auto agents = get_two_agents();
    if(!agents.second) GTEST_SKIP() << "fewer than two GPU agents available";

    auto agent_a = agents.first->get_rocp_agent()->id;
    auto agent_b = agents.second->get_rocp_agent()->id;

    auto add = [](rocprofiler_context_id_t ctx, rocprofiler_agent_id_t id) {
        return rocprofiler_configure_dispatch_thread_trace_service(
            ctx, id, nullptr, 0, noop_dispatch_cb, noop_shader_cb, nullptr);
    };

    // The tool can start a context before it finishes configuring ATT during initialization.
    rocprofiler_context_id_t left{};
    ASSERT_EQ(rocprofiler_create_context(&left), ROCPROFILER_STATUS_SUCCESS);
    ASSERT_EQ(rocprofiler_start_context(left), ROCPROFILER_STATUS_SUCCESS);
    ASSERT_EQ(add(left, agent_a), ROCPROFILER_STATUS_SUCCESS);
    auto right = make_att_context(agent_b);
    ASSERT_EQ(rocprofiler_start_context(right), ROCPROFILER_STATUS_SUCCESS);
    EXPECT_EQ(add(right, agent_a), ROCPROFILER_STATUS_ERROR_CONTEXT_CONFLICT);
    ASSERT_EQ(rocprofiler_stop_context(right), ROCPROFILER_STATUS_SUCCESS);

    ASSERT_EQ(add(right, agent_a), ROCPROFILER_STATUS_SUCCESS);
    EXPECT_EQ(rocprofiler_start_context(right), ROCPROFILER_STATUS_ERROR_CONTEXT_CONFLICT);
    // A failed two-GPU start leaves agent B free for the active context to add.
    ASSERT_EQ(add(left, agent_b), ROCPROFILER_STATUS_SUCCESS);
    EXPECT_TRUE(thread_trace::is_active_on_agent(agent_b));
    ASSERT_EQ(rocprofiler_stop_context(left), ROCPROFILER_STATUS_SUCCESS);
    ASSERT_EQ(rocprofiler_start_context(right), ROCPROFILER_STATUS_SUCCESS);
    ASSERT_EQ(rocprofiler_stop_context(right), ROCPROFILER_STATUS_SUCCESS);
}

TEST(thread_trace_per_agent, disjoint_agent_contexts_can_be_active_together)
{
    ASSERT_EQ(hsa_init(), HSA_STATUS_SUCCESS);
    test_init();

    auto agents = get_two_agents();
    if(!agents.second) GTEST_SKIP() << "fewer than two GPU agents available";

    for(bool device_a : {false, true})
        for(bool device_b : {false, true})
        {
            auto ctx_a = make_att_context(agents.first->get_rocp_agent()->id, device_a);
            auto ctx_b = make_att_context(agents.second->get_rocp_agent()->id, device_b);
            EXPECT_EQ(rocprofiler_start_context(ctx_a), ROCPROFILER_STATUS_SUCCESS);
            EXPECT_EQ(rocprofiler_start_context(ctx_b), ROCPROFILER_STATUS_SUCCESS);
            EXPECT_EQ(rocprofiler_stop_context(ctx_b), ROCPROFILER_STATUS_SUCCESS);
            EXPECT_EQ(rocprofiler_stop_context(ctx_a), ROCPROFILER_STATUS_SUCCESS);
        }
}

// The HSA write interceptor gates on is_active_on_agent(), so this is what decides whether a
// queue on an unrelated GPU stays on the fast path and keeps packet batching. A tracer is
// configured per agent, so an active context must claim only the agents it was configured for.
TEST(thread_trace_per_agent, is_active_on_agent_follows_the_configured_agents)
{
    ASSERT_EQ(hsa_init(), HSA_STATUS_SUCCESS);
    test_init();

    auto agents = get_two_agents();
    if(!agents.second) GTEST_SKIP() << "fewer than two GPU agents available";

    auto agent_a = agents.first->get_rocp_agent()->id;
    auto agent_b = agents.second->get_rocp_agent()->id;

    auto ctx = make_att_context(agent_b);

    // Registered but never started, so it claims nothing.
    EXPECT_FALSE(thread_trace::is_active_on_agent(agent_b));

    ASSERT_EQ(rocprofiler_start_context(ctx), ROCPROFILER_STATUS_SUCCESS);

    EXPECT_TRUE(thread_trace::is_active_on_agent(agent_b));
    EXPECT_FALSE(thread_trace::is_active_on_agent(agent_a));

    ASSERT_EQ(rocprofiler_stop_context(ctx), ROCPROFILER_STATUS_SUCCESS);
    EXPECT_FALSE(thread_trace::is_active_on_agent(agent_b));
}

TEST(thread_trace_per_agent, overlapping_agent_contexts_still_conflict)
{
    ASSERT_EQ(hsa_init(), HSA_STATUS_SUCCESS);
    test_init();

    auto agents = get_two_agents();
    if(!agents.first) GTEST_SKIP() << "no GPU agent available";

    auto agent_a = agents.first->get_rocp_agent()->id;
    for(bool device_a : {false, true})
        for(bool device_b : {false, true})
        {
            auto ctx_a = make_att_context(agent_a, device_a);
            auto ctx_b = make_att_context(agent_a, device_b);
            ASSERT_EQ(rocprofiler_start_context(ctx_a), ROCPROFILER_STATUS_SUCCESS);
            EXPECT_EQ(rocprofiler_start_context(ctx_b), ROCPROFILER_STATUS_ERROR_CONTEXT_CONFLICT);
            ASSERT_EQ(rocprofiler_stop_context(ctx_a), ROCPROFILER_STATUS_SUCCESS);
        }
}

TEST(thread_trace_per_agent, device_trace_leaves_application_queues_unprofiled)
{
    ASSERT_EQ(hsa_init(), HSA_STATUS_SUCCESS);
    test_init();

    auto agents = get_two_agents();
    if(!agents.first) GTEST_SKIP() << "no GPU agent available";
    auto id = agents.first->get_rocp_agent()->id;

    auto device = make_att_context(id, true);
    ASSERT_EQ(rocprofiler_start_context(device), ROCPROFILER_STATUS_SUCCESS);
    EXPECT_FALSE(hsa::enable_queue_intercept());
    EXPECT_FALSE(hsa::queue_needs_profiler(id));
    EXPECT_FALSE(thread_trace::is_active_on_agent(id));
    EXPECT_FALSE(hsa::get_queue_controller()->is_serialization_enabled(id));

    // A separate kernel tracing consumer needs queue interception. Its queues still
    // must not receive the hardware profiler-enable packet on behalf of device ATT.
    auto tracing = rocprofiler_context_id_t{};
    ASSERT_EQ(rocprofiler_create_context(&tracing), ROCPROFILER_STATUS_SUCCESS);
    ASSERT_EQ(rocprofiler_configure_callback_tracing_service(
                  tracing,
                  ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH,
                  nullptr,
                  0,
                  [](rocprofiler_callback_tracing_record_t, rocprofiler_user_data_t*, void*) {},
                  nullptr),
              ROCPROFILER_STATUS_SUCCESS);
    EXPECT_TRUE(hsa::enable_queue_intercept());
    EXPECT_FALSE(hsa::queue_needs_profiler(id));

    auto dispatch_id = agents.second ? agents.second->get_rocp_agent()->id : id;
    make_att_context(dispatch_id);
    EXPECT_TRUE(hsa::queue_needs_profiler(dispatch_id));
    if(agents.second)
    {
        EXPECT_FALSE(hsa::queue_needs_profiler(id));
    }
    EXPECT_EQ(rocprofiler_stop_context(device), ROCPROFILER_STATUS_SUCCESS);
}

TEST(thread_trace_per_agent, serialization_is_scoped_to_the_contexts_agents)
{
    ASSERT_EQ(hsa_init(), HSA_STATUS_SUCCESS);
    test_init();

    auto agents = get_two_agents();
    if(!agents.second) GTEST_SKIP() << "fewer than two GPU agents available";

    auto  agent_a    = agents.first->get_rocp_agent()->id;
    auto  agent_b    = agents.second->get_rocp_agent()->id;
    auto* controller = hsa::get_queue_controller();

    auto queue_a = hsa::PerAgentFakeQueue{*agents.first, {.handle = 501}};
    auto queue_b = hsa::PerAgentFakeQueue{*agents.second, {.handle = 502}};
    controller->serializer(&queue_a);
    controller->serializer(&queue_b);

    auto ctx = make_att_context(agent_b);
    ASSERT_EQ(rocprofiler_start_context(ctx), ROCPROFILER_STATUS_SUCCESS);

    EXPECT_TRUE(controller->is_serialization_enabled(agent_b));
    EXPECT_FALSE(controller->is_serialization_enabled(agent_a));

    ASSERT_EQ(rocprofiler_stop_context(ctx), ROCPROFILER_STATUS_SUCCESS);
    EXPECT_FALSE(controller->is_serialization_enabled(agent_b));
}
}  // namespace
