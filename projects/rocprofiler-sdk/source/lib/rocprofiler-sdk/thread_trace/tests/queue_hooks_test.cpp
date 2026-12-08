// MIT License
//
// Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.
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

#include "lib/rocprofiler-sdk/thread_trace/queue_hooks.hpp"
#include "lib/rocprofiler-sdk/agent.hpp"
#include "lib/rocprofiler-sdk/context/context.hpp"
#include "lib/rocprofiler-sdk/counters/tests/hsa_tables.hpp"
#include "lib/rocprofiler-sdk/hsa/agent_cache.hpp"
#include "lib/rocprofiler-sdk/hsa/hsa.hpp"
#include "lib/rocprofiler-sdk/hsa/queue.hpp"
#include "lib/rocprofiler-sdk/hsa/queue_controller.hpp"
#include "lib/rocprofiler-sdk/hsa/queue_hooks/client_ids.hpp"
#include "lib/rocprofiler-sdk/registration.hpp"
#include "lib/rocprofiler-sdk/thread_trace/core.hpp"
#include "lib/rocprofiler-sdk/thread_trace/tests/shared_resources.hpp"

#include <rocprofiler-sdk/experimental/thread_trace.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <chrono>
#include <future>

#include <gtest/gtest.h>
#include <hsa/hsa.h>

using namespace rocprofiler::counters::test_constants;
using namespace rocprofiler;

namespace rocprofiler
{
namespace hsa
{
class HookTestFakeQueue : public Queue
{
public:
    HookTestFakeQueue(const AgentCache& a, rocprofiler_queue_id_t id)
    : Queue(a, get_api_table())
    , _agent(a)
    , _id(id)
    {}

    const AgentCache&      get_agent() const final { return _agent; };
    rocprofiler_queue_id_t get_id() const final { return _id; };

    ~HookTestFakeQueue() override = default;

private:
    const AgentCache&      _agent;
    rocprofiler_queue_id_t _id = {};
};
}  // namespace hsa
}  // namespace rocprofiler

namespace
{
void
test_init()
{
    static bool _initialized = false;
    if(!_initialized)
    {
        _initialized = true;
        thread_trace::test::register_resource_cleanup();

        HsaApiTable table;
        table.amd_ext_ = &get_ext_table();
        table.core_    = &get_api_table();
        // ThreadTracerAgent reads these globals when resource_init() builds its agent map, so
        // they have to be populated the same way att_packet_test does.
        hsa::copy_table(table.core_, 0);
        hsa::copy_table(table.amd_ext_, 0);
        agent::construct_agent_cache(&table);
        ASSERT_TRUE(hsa::get_queue_controller() != nullptr);
        hsa::get_queue_controller()->init(get_api_table(), get_ext_table());
        registration::init_logging();
    }

    registration::set_init_status(-1);
    context::push_client(1);
}

// These tests dispatch on fake queues that never load a code object, so the tracer has to build
// its resources up front instead of deferring them to the first code-object load.
rocprofiler_thread_trace_parameter_t eager_resources = {
    ROCPROFILER_THREAD_TRACE_PARAMETER_RESOURCE_MODE,
    {ROCPROFILER_THREAD_TRACE_PARAMETER_RESOURCE_MODE_HSA}};

rocprofiler_thread_trace_control_flags_t
start_stop_dispatch_cb(rocprofiler_agent_id_t,
                       rocprofiler_queue_id_t,
                       rocprofiler_async_correlation_id_t,
                       rocprofiler_kernel_id_t,
                       rocprofiler_dispatch_id_t,
                       void*,
                       rocprofiler_user_data_t*)
{
    return ROCPROFILER_THREAD_TRACE_CONTROL_START_AND_STOP;
}

const hsa::AgentCache*
visible_agent()
{
    for(const auto& [_, agent] : hsa::get_queue_controller()->get_supported_agents())
        if(agent.get_rocp_agent() && agent.get_rocp_agent()->runtime_visibility.hsa) return &agent;
    return nullptr;
}

hsa::packet_data_t
enter_dispatch(rocprofiler_agent_id_t  agent,
               uint64_t                queue,
               uint64_t                dispatch  = 1,
               rocprofiler_user_data_t user_data = {})
{
    hsa::packet_data_t data{};
    auto&              info = data.callback_record.dispatch_info;
    info.agent_id           = agent;
    info.queue_id           = {.handle = queue};
    info.kernel_id          = 1;
    info.dispatch_id        = dispatch;
    data.user_data          = user_data;
    context::correlation_id correlation{};
    correlation.internal = 42;
    thread_trace::kernel_dispatch_phase_enter_hook(data, &correlation);
    return data;
}

TEST(ThreadTraceQueueHooks, IsActiveOnAgentReturnsFalseWhenNoContextActive)
{
    EXPECT_FALSE(
        rocprofiler::thread_trace::is_active_on_agent(rocprofiler_agent_id_t{.handle = 0}));
    EXPECT_FALSE(
        rocprofiler::thread_trace::is_active_on_agent(rocprofiler_agent_id_t{.handle = 1}));
}

// A dispatch instrumented while the context is active must still complete via
// kernel_dispatch_phase_exit_hook after stop_context clears the active slot.
void
check_inflight_completion(bool reinitialize)
{
    ASSERT_EQ(hsa_init(), HSA_STATUS_SUCCESS);
    test_init();

    const auto* att_agent = visible_agent();
    if(!att_agent) GTEST_SKIP() << "no ATT-capable GPU agent available";

    size_t shader_callbacks = 0;
    auto ctx = rocprofiler_context_id_t{0};
    ASSERT_EQ(rocprofiler_create_context(&ctx), ROCPROFILER_STATUS_SUCCESS);
    ASSERT_EQ(rocprofiler_configure_dispatch_thread_trace_service(
                  ctx,
                  att_agent->get_rocp_agent()->id,
                  &eager_resources,
                  1,
                  start_stop_dispatch_cb,
                  [](rocprofiler_thread_trace_shader_data_t, rocprofiler_user_data_t data) {
                      ++*static_cast<size_t*>(data.ptr);
                  },
                  &shader_callbacks),
              ROCPROFILER_STATUS_SUCCESS);
    ASSERT_EQ(rocprofiler_start_context(ctx), ROCPROFILER_STATUS_SUCCESS);

    auto* ctx_p = context::get_mutable_registered_context(ctx);
    ASSERT_TRUE(ctx_p && ctx_p->thread_trace);
    auto& tracer = *ctx_p->thread_trace;

    // thread_trace::initialize() only calls resource_init() on contexts that already exist when
    // the HSA runtime registers. This context is created afterwards, so its agent map is still
    // empty and pre_kernel_call would bail out before building a packet.
    tracer.resource_init();

    auto data = enter_dispatch(att_agent->get_rocp_agent()->id, 901, 1, {.ptr = &shader_callbacks});
    ASSERT_EQ(data.instrumentation_packets.size(), 1U);
    EXPECT_TRUE(data.is_serialized);
    ASSERT_EQ(rocprofiler_stop_context(ctx), ROCPROFILER_STATUS_SUCCESS);
    EXPECT_FALSE(thread_trace::is_active_on_agent(att_agent->get_rocp_agent()->id));
    EXPECT_EQ(shader_callbacks, 0U);
    if(reinitialize)
    {
        tracer.resource_deinit();
        EXPECT_TRUE(tracer.get_agents().empty());
        tracer.resource_init();
    }
    thread_trace::kernel_dispatch_phase_exit_hook(data);
    EXPECT_EQ(shader_callbacks > 0, !reinitialize);
    EXPECT_EQ(rocprofiler_start_context(ctx), ROCPROFILER_STATUS_ERROR_CONTEXT_CONFLICT);
    data.instrumentation_packets.clear();
    EXPECT_FALSE(
        hsa::get_queue_controller()->is_serialization_enabled(att_agent->get_rocp_agent()->id));
    EXPECT_EQ(rocprofiler_start_context(ctx), ROCPROFILER_STATUS_SUCCESS);
    EXPECT_EQ(rocprofiler_stop_context(ctx), ROCPROFILER_STATUS_SUCCESS);

    registration::set_init_status(1);
    registration::finalize();
    context::pop_client(1);
}

TEST(ThreadTraceQueueHooks, StopContextInFlightCompletionRoutesViaHookPath)
{
    check_inflight_completion(false);
}

TEST(ThreadTraceQueueHooks, CompletionAfterResourceDeinitStillDrains)
{
    check_inflight_completion(true);
}

void
check_dispatch_handoff(bool device)
{
    ASSERT_EQ(hsa_init(), HSA_STATUS_SUCCESS);
    test_init();
    const auto* agent = visible_agent();
    if(!agent) GTEST_SKIP() << "no ATT-capable GPU agent available";
    const auto id           = agent->get_rocp_agent()->id;
    auto       make_context = [&](bool device_mode) {
        rocprofiler_context_id_t ctx{};
        EXPECT_EQ(rocprofiler_create_context(&ctx), ROCPROFILER_STATUS_SUCCESS);
        auto shader = [](rocprofiler_thread_trace_shader_data_t, rocprofiler_user_data_t) {};
        auto status =
            device_mode
                      ? rocprofiler_configure_device_thread_trace_service(
                      ctx, id, &eager_resources, 1, shader, {})
                      : rocprofiler_configure_dispatch_thread_trace_service(
                      ctx, id, &eager_resources, 1, start_stop_dispatch_cb, shader, nullptr);
        EXPECT_EQ(status, ROCPROFILER_STATUS_SUCCESS);
        context::get_mutable_registered_context(ctx)->thread_trace->resource_init();
        return ctx;
    };
    const auto ctx_a = make_context(false);
    const auto ctx_b = make_context(device);
    thread_trace::start_active_contexts();
    ASSERT_EQ(rocprofiler_start_context(ctx_a), ROCPROFILER_STATUS_SUCCESS);
    {
        auto a = enter_dispatch(id, 1001);
        ASSERT_EQ(a.instrumentation_packets.size(), 1U);
        ASSERT_EQ(rocprofiler_stop_context(ctx_a), ROCPROFILER_STATUS_SUCCESS);
        EXPECT_EQ(rocprofiler_start_context(ctx_b), ROCPROFILER_STATUS_ERROR_CONTEXT_CONFLICT);
        thread_trace::kernel_dispatch_phase_exit_hook(a);
    }
    ASSERT_EQ(rocprofiler_start_context(ctx_b), ROCPROFILER_STATUS_SUCCESS);
    if(!device)
    {
        auto b = enter_dispatch(id, 1002);
        ASSERT_EQ(b.instrumentation_packets.size(), 1U);
        thread_trace::kernel_dispatch_phase_exit_hook(b);
    }
    ASSERT_EQ(rocprofiler_stop_context(ctx_b), ROCPROFILER_STATUS_SUCCESS);
    registration::set_init_status(1);
    registration::finalize();
    context::pop_client(1);
}

TEST(ThreadTraceQueueHooks, DispatchContextsHandOffAfterPacketRetirement)
{
    check_dispatch_handoff(false);
}

TEST(ThreadTraceQueueHooks, DeviceStartConflictsWhileDispatchInFlight)
{
    check_dispatch_handoff(true);
}

TEST(ThreadTraceQueueHooks, StopFromSelectionKeepsBothPacketsAndSerializer)
{
    ASSERT_EQ(hsa_init(), HSA_STATUS_SUCCESS);
    test_init();
    auto*       controller = hsa::get_queue_controller();
    const auto* cache      = visible_agent();
    if(!cache) GTEST_SKIP() << "no visible GPU";
    const auto id = cache->get_rocp_agent()->id;
    struct selection_t
    {
        rocprofiler_context_id_t ctx{};
        std::promise<void>       selecting;
        std::promise<void>       stopped;
    } selection;
    auto select = [](rocprofiler_agent_id_t,
                     rocprofiler_queue_id_t,
                     rocprofiler_async_correlation_id_t,
                     rocprofiler_kernel_id_t,
                     rocprofiler_dispatch_id_t dispatch,
                     void*                     data,
                     rocprofiler_user_data_t*) {
        auto& state = *static_cast<selection_t*>(data);
        if(dispatch == 1) return ROCPROFILER_THREAD_TRACE_CONTROL_NONE;
        if(dispatch == 2)
        {
            state.selecting.set_value();
            EXPECT_EQ(state.stopped.get_future().wait_for(std::chrono::seconds{3}),
                      std::future_status::ready);
        }
        else if(dispatch == 3)
        {
            EXPECT_EQ(rocprofiler_stop_context(state.ctx), ROCPROFILER_STATUS_SUCCESS);
            EXPECT_EQ(rocprofiler_start_context(state.ctx),
                      ROCPROFILER_STATUS_ERROR_CONTEXT_CONFLICT);
            state.stopped.set_value();
        }
        else
            ADD_FAILURE() << "selection callback after stop";
        return ROCPROFILER_THREAD_TRACE_CONTROL_START_AND_STOP;
    };
    ASSERT_EQ(rocprofiler_create_context(&selection.ctx), ROCPROFILER_STATUS_SUCCESS);
    rocprofiler_thread_trace_parameter_t options[] = {
        eager_resources, {ROCPROFILER_THREAD_TRACE_PARAMETER_SERIALIZE_ALL, {1}}};
    auto shader = [](rocprofiler_thread_trace_shader_data_t, rocprofiler_user_data_t) {};
    ASSERT_EQ(rocprofiler_configure_dispatch_thread_trace_service(
                  selection.ctx, id, options, 2, select, shader, &selection),
              ROCPROFILER_STATUS_SUCCESS);
    auto other = rocprofiler_context_id_t{};
    ASSERT_EQ(rocprofiler_create_context(&other), ROCPROFILER_STATUS_SUCCESS);
    ASSERT_EQ(rocprofiler_configure_dispatch_thread_trace_service(
                  other, id, options, 2, start_stop_dispatch_cb, shader, nullptr),
              ROCPROFILER_STATUS_SUCCESS);
    context::get_mutable_registered_context(selection.ctx)->thread_trace->resource_init();
    ASSERT_EQ(rocprofiler_start_context(selection.ctx), ROCPROFILER_STATUS_SUCCESS);
    hsa::HookTestFakeQueue queue(*cache, {.handle = 11});
    auto& serializer = controller->serializer(&queue);
    ASSERT_EQ(hsa_signal_create(0, 0, nullptr, &queue.ready_signal), HSA_STATUS_SUCCESS);
    ASSERT_EQ(hsa_signal_create(1, 0, nullptr, &queue.block_signal), HSA_STATUS_SUCCESS);
    auto enter = [&](uint64_t dispatch) {
        return enter_dispatch(id, queue.get_id().handle, dispatch);
    };
    auto declined = enter(1);
    ASSERT_TRUE(declined.is_serialized);
    ASSERT_EQ(declined.instrumentation_packets.size(), 1U);
    EXPECT_TRUE(declined.instrumentation_packets.front().first->before_krn_pkt.empty());
    EXPECT_TRUE(declined.instrumentation_packets.front().first->after_krn_pkt.empty());
    auto selecting = selection.selecting.get_future();
    auto pending   = std::async(std::launch::async, [&] { return enter(2); });
    ASSERT_EQ(selecting.wait_for(std::chrono::seconds{3}), std::future_status::ready);
    auto second = enter(3);
    auto first  = pending.get();
    ASSERT_TRUE(first.is_serialized);
    ASSERT_TRUE(second.is_serialized);
    ASSERT_EQ(first.instrumentation_packets.size(), 1U);
    ASSERT_EQ(second.instrumentation_packets.size(), 1U);
    auto after_stop = enter(4);
    EXPECT_TRUE(after_stop.is_serialized);
    ASSERT_EQ(after_stop.instrumentation_packets.size(), 1U);
    EXPECT_TRUE(after_stop.instrumentation_packets.front().first->before_krn_pkt.empty());
    EXPECT_TRUE(thread_trace::is_active_on_agent(id));
    EXPECT_TRUE(controller->is_serialization_enabled(id));
    EXPECT_GE(serializer.rlock([&](const auto& s) { return s.kernel_dispatch(queue).size(); }), 2U);
    auto retire = [](hsa::packet_data_t& data) {
        thread_trace::kernel_dispatch_phase_exit_hook(data);
        data.instrumentation_packets.clear();
    };
    retire(second);
    EXPECT_EQ(rocprofiler_start_context(other), ROCPROFILER_STATUS_ERROR_CONTEXT_CONFLICT);
    EXPECT_TRUE(controller->is_serialization_enabled(id));
    retire(first);
    EXPECT_EQ(rocprofiler_start_context(other), ROCPROFILER_STATUS_ERROR_CONTEXT_CONFLICT);
    EXPECT_TRUE(controller->is_serialization_enabled(id));
    retire(declined);
    EXPECT_FALSE(thread_trace::is_active_on_agent(id));
    EXPECT_TRUE(controller->is_serialization_enabled(id));
    EXPECT_EQ(rocprofiler_start_context(other), ROCPROFILER_STATUS_SUCCESS);
    EXPECT_EQ(rocprofiler_stop_context(other), ROCPROFILER_STATUS_SUCCESS);
    // The late kernel received its barriers before retirement. Its completion must
    // release the queue token even after the old context has given up the GPU.
    serializer.wlock([&](auto& s) {
        s.queue_ready(nullptr, queue);
        s.kernel_completion_signal(queue, after_stop.is_serialized);
    });
    EXPECT_EQ(hsa_signal_load_scacquire(queue.block_signal), 1);
    EXPECT_EQ(hsa_signal_load_scacquire(queue.ready_signal), 0);
    retire(after_stop);
    EXPECT_FALSE(controller->is_serialization_enabled(id));
    hsa_signal_destroy(queue.block_signal);
    hsa_signal_destroy(queue.ready_signal);
    registration::set_init_status(1);
    registration::finalize();
    context::pop_client(1);
}

// Once an idle context stops, a late hook has no serialization obligation.
TEST(ThreadTraceQueueHooks, StoppedIdleContextReleasesSerializeAll)
{
    ASSERT_EQ(hsa_init(), HSA_STATUS_SUCCESS);
    test_init();

    const auto* att_agent = visible_agent();
    if(!att_agent) GTEST_SKIP() << "no ATT-capable GPU agent available";

    auto serialize_all  = rocprofiler_thread_trace_parameter_t{};
    serialize_all.type  = ROCPROFILER_THREAD_TRACE_PARAMETER_SERIALIZE_ALL;
    serialize_all.value = 1;

    auto ctx = rocprofiler_context_id_t{0};
    ASSERT_EQ(rocprofiler_create_context(&ctx), ROCPROFILER_STATUS_SUCCESS);
    ASSERT_EQ(rocprofiler_configure_dispatch_thread_trace_service(
                  ctx,
                  att_agent->get_rocp_agent()->id,
                  &serialize_all,
                  1,
                  start_stop_dispatch_cb,
                  [](rocprofiler_thread_trace_shader_data_t, rocprofiler_user_data_t) {},
                  nullptr),
              ROCPROFILER_STATUS_SUCCESS);
    ASSERT_EQ(rocprofiler_start_context(ctx), ROCPROFILER_STATUS_SUCCESS);

    auto* ctx_p = context::get_mutable_registered_context(ctx);
    ASSERT_TRUE(ctx_p && ctx_p->thread_trace);
    auto& tracer = *ctx_p->thread_trace;
    tracer.resource_init();

    ASSERT_EQ(rocprofiler_stop_context(ctx), ROCPROFILER_STATUS_SUCCESS);

    auto data = enter_dispatch(att_agent->get_rocp_agent()->id, 903);
    EXPECT_TRUE(data.instrumentation_packets.empty());
    EXPECT_FALSE(data.is_serialized);

    registration::set_init_status(1);
    registration::finalize();
    context::pop_client(1);
}
}  // namespace
