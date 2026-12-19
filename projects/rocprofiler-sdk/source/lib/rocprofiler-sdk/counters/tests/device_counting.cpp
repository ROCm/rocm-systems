// MIT License
//
// Copyright (c) 2024-2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "lib/common/filesystem.hpp"
#include "lib/common/logging.hpp"
#include "lib/common/scope_destructor.hpp"
#include "lib/common/utility.hpp"
#include "lib/rocprofiler-sdk/agent.hpp"
#include "lib/rocprofiler-sdk/context/context.hpp"
#include "lib/rocprofiler-sdk/counters/ioctl.hpp"
#include "lib/rocprofiler-sdk/counters/metrics.hpp"
#include "lib/rocprofiler-sdk/counters/tests/code_object_loader.hpp"
#include "lib/rocprofiler-sdk/counters/tests/hsa_tables.hpp"
#include "lib/rocprofiler-sdk/details/kfd_ioctl.h"
#include "lib/rocprofiler-sdk/hsa/agent_cache.hpp"
#include "lib/rocprofiler-sdk/hsa/queue_controller.hpp"
#include "lib/rocprofiler-sdk/pc_sampling/ioctl/ioctl_adapter.hpp"
#include "lib/rocprofiler-sdk/platform/wsl/agent.hpp"
#include "lib/rocprofiler-sdk/registration.hpp"

#include <rocprofiler-sdk/buffer.h>
#include <rocprofiler-sdk/dispatch_counting_service.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <gtest/gtest.h>
#include <hsa/hsa.h>
#include <hsa/hsa_api_trace.h>
#include <hsa/hsa_ext_amd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>

using namespace rocprofiler::counters::test_constants;
using namespace rocprofiler::counters::testing;
using namespace rocprofiler;

#define ROCPROFILER_CALL(result, msg)                                                              \
    {                                                                                              \
        rocprofiler_status_t CHECKSTATUS = result;                                                 \
        if(CHECKSTATUS != ROCPROFILER_STATUS_SUCCESS)                                              \
        {                                                                                          \
            std::string status_msg = rocprofiler_get_status_string(CHECKSTATUS);                   \
            std::cerr << "[" #result "][" << __FILE__ << ":" << __LINE__ << "] " << msg            \
                      << " failed with error code " << CHECKSTATUS << ": " << status_msg           \
                      << std::endl;                                                                \
            std::stringstream errmsg{};                                                            \
            errmsg << "[" #result "][" << __FILE__ << ":" << __LINE__ << "] " << msg " failure ("  \
                   << status_msg << ")";                                                           \
            ASSERT_EQ(CHECKSTATUS, ROCPROFILER_STATUS_SUCCESS) << errmsg.str();                    \
        }                                                                                          \
    }

namespace
{
auto
findDeviceMetrics(const hsa::AgentCache& agent, const std::unordered_set<std::string>& metrics)
{
    std::vector<counters::Metric> ret;
    auto                          mets         = counters::loadMetrics();
    const auto&                   all_counters = mets->arch_to_metric;
    ROCP_INFO << "Looking up counters for " << std::string(agent.name());
    const auto* gfx_metrics = common::get_val(all_counters, std::string(agent.name()));
    if(!gfx_metrics)
    {
        ROCP_INFO << "No counters found for " << std::string(agent.name());
        return ret;
    }

    for(const auto& counter : *gfx_metrics)
    {
        if(metrics.count(counter.name()) > 0 || metrics.empty())
        {
            ret.push_back(counter);
        }
    }
    return ret;
}

void
test_init()
{
    HsaApiTable table;
    table.amd_ext_ = &get_ext_table();
    table.core_    = &get_api_table();
    rocprofiler::hsa::copy_table(table.core_, 0);
    rocprofiler::hsa::copy_table(table.amd_ext_, 0);
    agent::construct_agent_cache(&table);
    ASSERT_TRUE(hsa::get_queue_controller() != nullptr);
    hsa::get_queue_controller()->init(get_api_table(), get_ext_table());
}

common::Synchronized<std::vector<rocprofiler_record_counter_t>>&
global_recs()
{
    static common::Synchronized<std::vector<rocprofiler_record_counter_t>> recs;
    return recs;
}

struct captured_sync_sample
{
    rocprofiler_agent_id_t                    expected_agent_id;
    std::vector<rocprofiler_counter_record_t> records;
};

common::Synchronized<std::vector<captured_sync_sample>>&
global_sync_samples()
{
    static common::Synchronized<std::vector<captured_sync_sample>> samples;
    return samples;
}

// At the AUTO performance level, gfx11/gfx12 GPUs gate the perfmon clock of some
// hardware blocks, so device counters from those blocks can read zero.
bool
zero_counter_in_auto_mode(const std::vector<rocprofiler_counter_record_t>& records)
{
    // KFD profiler interface v2+ keeps the perfmon clock on while profiling, so a zero
    // counter there is a real failure even at AUTO
    if(counters::perfmon_clock_supported()) return false;

    // negative and NaN values are failures, not the AUTO zero-counter condition
    for(const auto& record : records)
    {
        if(!(record.counter_value >= 0.0)) return false;
    }

    for(const auto& record : records)
    {
        if(record.counter_value != 0.0) continue;

        const auto* agent = rocprofiler::agent::get_agent(record.agent_id);
        if(!agent || !agent->name) continue;

        auto name = std::string_view{agent->name};
        if(name.substr(0, 5) != "gfx11" && name.substr(0, 5) != "gfx12") continue;

        auto level = std::string{};
        auto ifs   = std::ifstream{
            fmt::format("/sys/class/drm/renderD{}/device/power_dpm_force_performance_level",
                        agent->drm_render_minor)};
        if(ifs >> level && level == "auto") return true;
    }
    return false;
}

std::atomic<size_t>&
global_dispatch_header_count()
{
    static std::atomic<size_t> count{0};
    return count;
}

void
check_output_created(rocprofiler_context_id_t,
                     rocprofiler_buffer_id_t,
                     rocprofiler_record_header_t** headers,
                     size_t                        num_headers,
                     void*                         user_data,
                     uint64_t)
{
    // verifies that we got a record containing some data for a counter
    // does NOT validate the counters values.
    if(user_data == nullptr) return;

    uint64_t found_value = 0;
    for(size_t i = 0; i < num_headers; ++i)
    {
        auto* header = headers[i];
        if(header->category == ROCPROFILER_BUFFER_CATEGORY_COUNTERS &&
           header->kind == ROCPROFILER_COUNTER_RECORD_PROFILE_COUNTING_DISPATCH_HEADER)
        {
            global_dispatch_header_count().fetch_add(1, std::memory_order_relaxed);
        }
        else if(header->category == ROCPROFILER_BUFFER_CATEGORY_COUNTERS &&
                header->kind == ROCPROFILER_COUNTER_RECORD_VALUE)
        {
            // Print the returned counter data.
            auto* record = static_cast<rocprofiler_record_counter_t*>(header->payload);
            found_value  = std::max(found_value, record->user_data.value);
            // ROCP_INFO << fmt::format("Found counter value: {}", record->counter_value);
            global_recs().wlock([&](auto& data) { data.push_back(*record); });
        }
    }

    auto* signal = reinterpret_cast<hsa_signal_t*>(user_data);
    hsa_signal_store_relaxed(*signal, static_cast<int64_t>(found_value));
}

void
sort_counter_records(std::vector<rocprofiler_record_counter_t>& records)
{
    std::sort(records.begin(), records.end(), [](const auto& lhs, const auto& rhs) {
        return std::make_tuple(lhs.id,
                               lhs.counter_value,
                               lhs.dispatch_id,
                               lhs.agent_id.handle,
                               lhs.user_data.value) < std::make_tuple(rhs.id,
                                                                      rhs.counter_value,
                                                                      rhs.dispatch_id,
                                                                      rhs.agent_id.handle,
                                                                      rhs.user_data.value);
    });
}

// Distinct user_data per (metric, sample) so records belonging to one metric cannot be
// mistaken for a sample of the next metric.
uint64_t
sample_user_data(size_t metric_index, size_t sample_index, size_t sample_count)
{
    return ((metric_index - 1) * sample_count) + sample_index;
}

struct test_kernels
{
    CodeObject obj;

    test_kernels(const rocprofiler::hsa::AgentCache& agent)
    {
        CHECK(agent.get_rocp_agent());
        // The hsaco files are named after the HSA-reported ISA name (e.g. "gfx1250-strict"),
        // since that is what CMake's GPU_TARGETS used to compile them for. This can differ
        // from rocprofiler_agent_t::name, which is reconstructed from KFD's gfx_target_version
        // and intentionally omits ISA variant suffixes such as "-strict".
        char isa_name[64] = {};
        CHECK_EQ(hsa_agent_get_info(agent.get_hsa_agent(), HSA_AGENT_INFO_NAME, isa_name),
                 HSA_STATUS_SUCCESS);
        // Getting hasco Path
        std::string hasco_file_path = std::string(isa_name) + std::string("_agent_kernels.hsaco");
        search_hasco(common::filesystem::current_path(), hasco_file_path);
        CHECK_EQ(load_code_object(hasco_file_path, agent.get_hsa_agent(), obj), HSA_STATUS_SUCCESS);
    }

    uint64_t load_kernel(const rocprofiler::hsa::AgentCache& agent,
                         const std::string&                  kernel_name) const
    {
        Kernel kern;
        CHECK_EQ(get_kernel(obj, kernel_name, agent.get_hsa_agent(), kern), HSA_STATUS_SUCCESS);
        return kern.handle;
    }
};

uint16_t
packet_header(hsa_packet_type_t type)
{
    uint16_t header = type << HSA_PACKET_HEADER_TYPE;
    header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE;
    header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE;
    return header;
}

rocprofiler::hsa::rocprofiler_packet
gen_kernel_pkt(uint64_t obj)
{
    rocprofiler::hsa::rocprofiler_packet packet{};
    memset(((uint8_t*) &packet.kernel_dispatch) + 4, 0, sizeof(hsa_kernel_dispatch_packet_t) - 4);
    packet.kernel_dispatch.setup            = 1;
    packet.kernel_dispatch.header           = packet_header(HSA_PACKET_TYPE_KERNEL_DISPATCH);
    packet.kernel_dispatch.workgroup_size_x = 1;
    packet.kernel_dispatch.workgroup_size_y = 1;
    packet.kernel_dispatch.workgroup_size_z = 1;
    packet.kernel_dispatch.grid_size_x      = 1;
    packet.kernel_dispatch.grid_size_y      = 1;
    packet.kernel_dispatch.grid_size_z      = 1;
    packet.kernel_dispatch.kernel_object    = obj;
    packet.kernel_dispatch.kernarg_address  = nullptr;
    packet.kernel_dispatch.completion_signal.handle = 0;
    ROCP_INFO << fmt::format("{:x}", packet.kernel_dispatch.kernel_object);
    return packet;
}

uint64_t
submitPacket(hsa_queue_t* queue, const void* packet)
{
    const uint32_t slot_size_b = 0x40;

    // advance command queue
    const uint64_t write_idx = hsa_queue_add_write_index_scacq_screl(queue, 1);
    while((write_idx - hsa_queue_load_read_index_relaxed(queue)) >= queue->size)
    {
        sched_yield();
    }

    const uint32_t slot_idx = (uint32_t)(write_idx % queue->size);
    // NOLINTBEGIN(performance-no-int-to-ptr)
    uint32_t* queue_slot =
        reinterpret_cast<uint32_t*>((uintptr_t)(queue->base_address) + (slot_idx * slot_size_b));
    const uint32_t* slot_data = reinterpret_cast<const uint32_t*>(packet);

    // Copy buffered commands into the queue slot.
    // Overwrite the AQL invalid header (first dword) last.
    // This prevents the slot from being read until it's fully written.
    memcpy(&queue_slot[1], &slot_data[1], slot_size_b - sizeof(uint32_t));
    std::atomic<uint32_t>* header_atomic_ptr =
        reinterpret_cast<std::atomic<uint32_t>*>(&queue_slot[0]);
    // NOLINTEND(performance-no-int-to-ptr)
    header_atomic_ptr->store(slot_data[0], std::memory_order_release);

    // ringdoor bell
    hsa_signal_store_relaxed(queue->doorbell_signal, write_idx);

    return write_idx;
}

// Registration and HSA state required to drive the device counting service directly
// from a test body.
struct device_counting_registration_scope
{
    device_counting_registration_scope()
    : m_cleanup{[]() {
        registration::set_init_status(1);
        context::pop_client(1);
    }}
    {
        hsa_init();
        registration::init_logging();
        registration::set_init_status(-1);
        context::push_client(1);
        test_init();
        counters::device_counting_service_hsa_registration();
    }

    device_counting_registration_scope(const device_counting_registration_scope&) = delete;
    device_counting_registration_scope& operator=(const device_counting_registration_scope&) =
        delete;

private:
    common::scope_destructor m_cleanup;
};

struct argument_test_context
{
    rocprofiler_agent_id_t          agent          = {};
    rocprofiler_counter_id_t        counter        = {.handle = 0};
    rocprofiler_context_id_t        context        = {.handle = 0};
    rocprofiler_counter_config_id_t profile        = {};
    rocprofiler_status_t            profile_status = ROCPROFILER_STATUS_ERROR;
};

void
set_argument_test_profile(rocprofiler_context_id_t context_id,
                          rocprofiler_agent_id_t,
                          rocprofiler_device_counting_agent_cb_t set_config,
                          void*                                  user_data)
{
    auto* state           = static_cast<argument_test_context*>(user_data);
    state->profile_status = set_config(context_id, state->profile);
}

// Configures device counting for `counter` on the first agent that supports it, without a
// buffer and without a profiling queue. The argument validation tests only need a context
// they can sample, so they avoid the kernel loading and dispatch performed by test_run().
// `configured` stays false when no supported agent provides the counter; a failure of the
// setup itself is reported through ROCPROFILER_CALL rather than as a skip.
void
configure_argument_test_context(argument_test_context& state,
                                const std::string&     counter,
                                bool&                  configured)
{
    configured = false;
    for(const auto& [_, agent] : hsa::get_queue_controller()->get_supported_agents())
    {
        auto metrics = findDeviceMetrics(agent, {counter});
        if(metrics.empty() || !agent.get_rocp_agent()) continue;

        state.agent   = agent.get_rocp_agent()->id;
        state.counter = rocprofiler_counter_id_t{.handle = metrics.front().id()};
        ROCPROFILER_CALL(rocprofiler_create_context(&state.context), "context creation failed");
        ROCPROFILER_CALL(
            rocprofiler_create_counter_config(state.agent, &state.counter, 1, &state.profile),
            "profile creation failed");
        ROCPROFILER_CALL(
            rocprofiler_configure_device_counting_service(state.context,
                                                          rocprofiler_buffer_id_t{.handle = 0},
                                                          state.agent,
                                                          set_argument_test_profile,
                                                          &state),
            "device service configuration failed");

        agent::get_agent_cache(agent.get_rocp_agent())
            ->init_device_counting_service_queue(get_api_table(), get_ext_table());
        configured = true;
        return;
    }
}

struct device_counting_run_options
{
    rocprofiler_counter_flag_t      flags = ROCPROFILER_COUNTER_FLAG_NONE;
    std::unordered_set<std::string> test_metrics;
    size_t                          delay                  = 1;
    bool                            non_intercept          = false;
    size_t                          sample_count           = 1;
    size_t                          kernel_dispatch_count  = 5;
    bool                            sample_before_work     = false;
    bool                            capture_sync_samples   = false;
    bool                            require_positive_value = false;
    std::string                     required_expression;
};

}  // namespace

class device_counting_service_test : public ::testing::Test
{
protected:
    device_counting_service_test() {}

    void SetUp() override
    {
        // WSL/no-KFD: agent exposes no counter metrics; skip until KFD profiler
        // ioctl (or libhsakmt PM4 path) is available. When /dev/kfd is absent
        // (WSL2/DXG) device counting cannot open /dev/kfd for the profiling
        // queue and the service blocks forever waiting on hardware. Real-KFD CI
        // is unaffected because /dev/kfd is present there.
        if(!agent::kfd_device_available())
            GTEST_SKIP() << "WSL/no-KFD: agent exposes no counter metrics; skipping "
                            "until KFD profiler ioctl (or libhsakmt PM4 path) is available";
    }

    static void test_run(const device_counting_run_options& options)
    {
        global_sync_samples().wlock([](auto& data) { data.clear(); });
        global_dispatch_header_count().store(0, std::memory_order_relaxed);

        size_t expression_metrics_tested = 0;
        bool   abort_focused_test        = false;

        hsa_init();
        // Limit each barrier wait so a stalled dispatch fails the test before counter sampling.
        constexpr uint64_t barrier_timeout_seconds = 5;
        uint64_t           ticks_per_second        = 0;
        ASSERT_EQ(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &ticks_per_second),
                  HSA_STATUS_SUCCESS);
        registration::init_logging();
        registration::set_init_status(-1);
        context::push_client(1);
        auto registration_cleanup = common::scope_destructor{[]() {
            registration::set_init_status(1);
            context::pop_client(1);
        }};
        test_init();
        // rocprofiler_debugger_block();
        counters::device_counting_service_hsa_registration();

        std::string kernel_name = "null_kernel";

        ASSERT_TRUE(hsa::get_queue_controller() != nullptr);
        ASSERT_GT(hsa::get_queue_controller()->get_supported_agents().size(), 0);
        for(const auto& [_, agent] : hsa::get_queue_controller()->get_supported_agents())
        {
            auto metrics = findDeviceMetrics(agent, options.test_metrics);
            if(!options.required_expression.empty())
            {
                metrics.erase(std::remove_if(metrics.begin(),
                                             metrics.end(),
                                             [&](const auto& metric) {
                                                 return metric.expression().find(
                                                            options.required_expression) ==
                                                        std::string::npos;
                                             }),
                              metrics.end());
            }
            if(metrics.empty() && !options.required_expression.empty())
            {
                continue;
            }
            ASSERT_FALSE(metrics.empty());
            if(!options.required_expression.empty()) expression_metrics_tested += metrics.size();
            ASSERT_TRUE(agent.get_rocp_agent());
            const auto   configured_agent_id = agent.get_rocp_agent()->id;
            test_kernels kernel_loader(agent);
            auto         kernel_handle = kernel_loader.load_kernel(agent, kernel_name);
            auto         kernel_pkt    = gen_kernel_pkt(kernel_handle);

            hsa_queue_t* queue;
            CHECK_EQ(hsa_queue_create(agent.get_hsa_agent(),
                                      64,
                                      HSA_QUEUE_TYPE_SINGLE,
                                      nullptr,
                                      nullptr,
                                      UINT32_MAX,
                                      UINT32_MAX,
                                      &queue),
                     HSA_STATUS_SUCCESS);

            hsa_signal_t profiler_signal{};
            CHECK_EQ(hsa_signal_create(1, 0, nullptr, &profiler_signal), HSA_STATUS_SUCCESS);

            CHECK(agent.cpu_pool().handle != 0);
            CHECK(agent.get_hsa_agent().handle != 0);
            // Set state of the queue to allow profiling (may not be needed since AQL
            // may do this in the future).
            if(!options.non_intercept)
            {
                // This simulates the presence of us intercepting queues on queue creation.
                // This is identical to the standard device counting use case where only a single
                // process is being profiled.
                hsa_amd_profiling_set_profiler_enabled(queue, 1);
                aql::set_profiler_active_on_queue(
                    agent.cpu_pool(), agent.get_hsa_agent(), [&](hsa::rocprofiler_packet pkt) {
                        pkt.ext_amd_aql_pm4.completion_signal = profiler_signal;
                        submitPacket(queue, (const void*) &pkt);

                        if(hsa_signal_wait_relaxed(profiler_signal,
                                                   HSA_SIGNAL_CONDITION_EQ,
                                                   0,
                                                   UINT64_MAX,
                                                   HSA_WAIT_STATE_BLOCKED) != 0)
                        {
                            ROCP_FATAL << "Failed to set profiling mode on queue";
                        }
                        hsa_signal_store_relaxed(profiler_signal, 1);
                    });
            }
            else
            {
                // In the non_intercept case, we are simulating queues that are created without
                // interception on the system. This case is used to test the device counting service
                // in modes where a system profiler would be present (and we would not have the
                // ability to intercept queues in order to do the above operations).
            }

            rocprofiler::hsa::rocprofiler_packet barrier{};

            hsa_signal_t barrier_signal{};
            CHECK_EQ(hsa_signal_create(1, 0, nullptr, &barrier_signal), HSA_STATUS_SUCCESS);
            barrier.barrier_and.header = packet_header(HSA_PACKET_TYPE_BARRIER_AND);
            barrier.barrier_and.header |= 1 << HSA_PACKET_HEADER_BARRIER;
            barrier.barrier_and.completion_signal = barrier_signal;

            hsa_signal_t found_data{};
            CHECK_EQ(hsa_signal_create(0, 0, nullptr, &found_data), HSA_STATUS_SUCCESS);
            size_t track_metric = 0;
            for(auto& metric : metrics)
            {
                std::vector<rocprofiler_counter_record_t> buffered_sync_records;
                track_metric++;
                ROCP_INFO << "Testing metric " << metric.name();
                rocprofiler_counter_id_t id  = {.handle = metric.id()};
                rocprofiler_context_id_t ctx = {.handle = 0};
                ROCPROFILER_CALL(rocprofiler_create_context(&ctx), "context creation failed");
                rocprofiler_buffer_id_t opt_buff_id = {.handle = 0};
                ROCPROFILER_CALL(rocprofiler_create_buffer(ctx,
                                                           500 * sizeof(size_t),
                                                           500 * sizeof(size_t),
                                                           ROCPROFILER_BUFFER_POLICY_LOSSLESS,
                                                           check_output_created,
                                                           &found_data,
                                                           &opt_buff_id),
                                 "Could not create buffer");
                /**
                 * Check profile construction
                 */
                rocprofiler_counter_config_id_t cfg_id = {.handle = 0};
                ROCPROFILER_CALL(
                    rocprofiler_create_counter_config(configured_agent_id, &id, 1, &cfg_id),
                    "Unable to create profile");

                ROCPROFILER_CALL(
                    rocprofiler_configure_device_counting_service(
                        ctx,
                        opt_buff_id,
                        configured_agent_id,
                        [](rocprofiler_context_id_t context_id,
                           rocprofiler_agent_id_t,
                           rocprofiler_device_counting_agent_cb_t set_config,
                           void*                                  user_data) {
                            CHECK(user_data);
                            if(auto status = set_config(
                                   context_id,
                                   *static_cast<rocprofiler_counter_config_id_t*>(user_data));
                               status != ROCPROFILER_STATUS_SUCCESS)
                            {
                                ROCP_FATAL << rocprofiler_get_status_string(status);
                            }
                        },
                        static_cast<void*>(&cfg_id)),
                    "Could not create agent collection");

                // This queue will only be present if a context exists when AgentCache is
                // construction This is a workaround for the test environment since we create
                // contexts after AgentCache constructed.
                agent::get_agent_cache(agent.get_rocp_agent())
                    ->init_device_counting_service_queue(get_api_table(), get_ext_table());

                hsa_signal_store_screlease(barrier_signal, 1);
                hsa_signal_store_screlease(found_data, 0);
                global_recs().wlock([](auto& data) { data.clear(); });
                auto status = rocprofiler_start_context(ctx);
                if(status == ROCPROFILER_STATUS_ERROR_NO_HARDWARE_COUNTERS)
                {
                    ROCP_INFO << fmt::format("No hardware counters for {}, skipping",
                                             metric.name());
                    continue;
                }
                else if(status != ROCPROFILER_STATUS_SUCCESS)
                {
                    ROCP_FATAL << "Failed to start context - "
                               << rocprofiler_get_status_string(status);
                }

                ROCPROFILER_CALL(status, "Could not start context");

                auto submit_work = [&]() {
                    hsa_signal_store_screlease(barrier_signal, 1);
                    for(size_t i = 0; i < options.kernel_dispatch_count; ++i)
                        submitPacket(queue, &kernel_pkt);
                    submitPacket(queue, &barrier);
                    usleep(options.delay);
                    // These short dispatches can retire without waking a blocked host waiter.
                    // Check the signal itself and report a genuinely unfinished barrier.
                    return hsa_signal_wait_scacquire(barrier_signal,
                                                     HSA_SIGNAL_CONDITION_EQ,
                                                     0,
                                                     barrier_timeout_seconds * ticks_per_second,
                                                     HSA_WAIT_STATE_ACTIVE) == 0;
                };

                uint64_t last_sample_user_data = 0;
                auto     sample_once           = [&](size_t sample_idx) {
                    last_sample_user_data =
                        sample_user_data(track_metric, sample_idx, options.sample_count);
                    if(options.flags == ROCPROFILER_COUNTER_FLAG_ASYNC)
                    {
                        ROCPROFILER_CALL(rocprofiler_sample_device_counting_service(
                                             ctx,
                                             {.value = last_sample_user_data},
                                             options.flags,
                                             nullptr,
                                             nullptr),
                                         "Could not sample");
                    }
                    else
                    {
                        std::vector<rocprofiler_counter_record_t> output_records(10000);
                        size_t                                    out_count = output_records.size();
                        ROCPROFILER_CALL(rocprofiler_sample_device_counting_service(
                                             ctx,
                                             {.value = last_sample_user_data},
                                             options.flags,
                                             output_records.data(),
                                             &out_count),
                                         "Could not sample");
                        output_records.resize(out_count);
                        for(const auto& record : output_records)
                            EXPECT_EQ(record.agent_id.handle, configured_agent_id.handle);
                        if(options.capture_sync_samples)
                        {
                            global_sync_samples().wlock([&](auto& data) {
                                data.emplace_back(
                                    captured_sync_sample{configured_agent_id, output_records});
                            });
                        }
                        buffered_sync_records.insert(buffered_sync_records.end(),
                                                     output_records.begin(),
                                                     output_records.end());
                    }
                };

                size_t sample_idx = 0;
                if(options.sample_before_work && options.sample_count > 0)
                {
                    sample_once(++sample_idx);
                }
                while(sample_idx < options.sample_count)
                {
                    if(!submit_work())
                    {
                        ADD_FAILURE() << "Barrier timed out for " << metric.name();
                        abort_focused_test = true;
                        break;
                    }
                    sample_once(++sample_idx);
                }

                ROCPROFILER_CALL(rocprofiler_stop_context(ctx), "Could not stop context");
                ROCPROFILER_CALL(rocprofiler_flush_buffer(opt_buff_id), "Could not flush buffer");
                if(abort_focused_test) break;

                if(options.sample_count > 0 &&
                   hsa_signal_wait_relaxed(found_data,
                                           HSA_SIGNAL_CONDITION_EQ,
                                           static_cast<int64_t>(last_sample_user_data),
                                           UINT64_MAX,
                                           HSA_WAIT_STATE_BLOCKED) !=
                       static_cast<int64_t>(last_sample_user_data))
                {
                    ROCP_FATAL << "Failed to get data for " << metric.name();
                }

                auto recs_local = global_recs().rlock([](const auto& data) { return data; });
                for(const auto& record : recs_local)
                    EXPECT_EQ(record.agent_id.handle, configured_agent_id.handle);
                if(options.sample_count > 0)
                {
                    // Each record must be stamped with the user_data of the sample that
                    // produced it, so the values seen must be exactly the values passed in.
                    auto observed_user_data = std::set<uint64_t>{};
                    auto expected_user_data = std::set<uint64_t>{};
                    for(const auto& record : recs_local)
                        observed_user_data.insert(record.user_data.value);
                    for(size_t idx = 1; idx <= options.sample_count; ++idx)
                        expected_user_data.insert(
                            sample_user_data(track_metric, idx, options.sample_count));
                    EXPECT_EQ(observed_user_data, expected_user_data) << metric.name();
                }
                if(options.require_positive_value)
                {
                    if(recs_local.empty())
                    {
                        ADD_FAILURE() << "No counter records collected for " << metric.name();
                        abort_focused_test = true;
                        break;
                    }
                    EXPECT_TRUE(
                        std::any_of(recs_local.begin(),
                                    recs_local.end(),
                                    [](const auto& record) { return record.counter_value > 0.0; }))
                        << metric.name();
                }

                if(options.flags != ROCPROFILER_COUNTER_FLAG_ASYNC)
                {
                    if(recs_local.size() != buffered_sync_records.size())
                    {
                        ROCP_FATAL << "Output size does not match: " << recs_local.size() << " "
                                   << buffered_sync_records.size();
                    }
                    sort_counter_records(recs_local);
                    sort_counter_records(buffered_sync_records);
                    if(!std::equal(recs_local.begin(),
                                   recs_local.end(),
                                   buffered_sync_records.begin(),
                                   [](const auto& a, const auto& b) {
                                       return a.id == b.id && a.counter_value == b.counter_value &&
                                              a.dispatch_id == b.dispatch_id &&
                                              a.agent_id.handle == b.agent_id.handle &&
                                              a.user_data.value == b.user_data.value;
                                   }))
                    {
                        ROCP_FATAL << "Output does not match between buffer and callback";
                    }
                }
            }
            hsa_queue_destroy(queue);
            hsa_signal_destroy(profiler_signal);
            hsa_signal_destroy(barrier_signal);
            hsa_signal_destroy(found_data);
            if(abort_focused_test) break;
        }
        if(abort_focused_test) return;
        if(!options.required_expression.empty() && expression_metrics_tested == 0)
        {
            GTEST_SKIP() << "No supported metric matches the required expression";
        }
    }

    static void test_run(rocprofiler_counter_flag_t flags = ROCPROFILER_COUNTER_FLAG_NONE,
                         const std::unordered_set<std::string>& test_metrics  = {},
                         size_t                                 delay         = 1,
                         bool                                   non_intercept = false)
    {
        device_counting_run_options options{};
        options.flags         = flags;
        options.test_metrics  = test_metrics;
        options.delay         = delay;
        options.non_intercept = non_intercept;
        test_run(options);
    }

    // Inject AQL Packets directly into a userspace queue. This tests that the packets
    // we get from AQLProfile work as expected. A failure in this test means that the AQL
    // packets are likely not valid.
    static void check_raw_aql_packets(const std::string&         metric_to_test,
                                      size_t                     iter_count,
                                      const std::vector<double>& min_expected_values)
    {
        using namespace rocprofiler::counters;
        using namespace rocprofiler::hsa;

        auto header_pkt = [](hsa_packet_type_t type) {
            uint16_t header = type << HSA_PACKET_HEADER_TYPE;
            header |= 1 << HSA_PACKET_HEADER_BARRIER;
            header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE;
            header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE;
            return header;
        };

        registration::init_logging();
        registration::set_init_status(-1);
        context::push_client(1);

        CHECK_EQ(hsa_init(), HSA_STATUS_SUCCESS);
        test_init();

        const auto& supported_agents = hsa::get_queue_controller()->get_supported_agents();
        ASSERT_GT(supported_agents.size(), 0);

        int*                             gpuMem;
        [[maybe_unused]] hipDeviceProp_t devProp;
        auto                             status = hipGetDeviceProperties(&devProp, 0);
        CHECK_EQ(status, hipSuccess);
        status = hipMalloc((void**) &gpuMem, 1 * sizeof(int));
        CHECK_EQ(status, hipSuccess);

        bool test_ran = false;
        CHECK(!supported_agents.empty());
        for(const auto& [_, gpu_agent] : supported_agents)
        {
            test_kernels kernel_loader(gpu_agent);
            auto         kernel_handle = kernel_loader.load_kernel(gpu_agent, "null_kernel");

            ROCP_INFO << fmt::format("Running test on agent {:x}",
                                     gpu_agent.get_hsa_agent().handle);
            auto        ast_map   = counters::get_ast_map();
            const auto* agent_map = rocprofiler::common::get_val(ast_map->arch_to_counter_asts,
                                                                 std::string(gpu_agent.name()));
            CHECK(agent_map);
            const auto* original_ast = rocprofiler::common::get_val(*agent_map, metric_to_test);
            CHECK(original_ast);
            auto                       counter_ast = *original_ast;
            std::set<counters::Metric> required_counters;
            counter_ast.get_required_counters(*agent_map, required_counters);
            std::vector<counters::Metric> req_cnt(required_counters.begin(),
                                                  required_counters.end());
            CHECK(!req_cnt.empty());
            aql::CounterPacketConstruct pkt_constructor(gpu_agent.get_rocp_agent()->id, req_cnt);

            // Construct the queue to test on
            hsa_queue_t* queue;
            CHECK_EQ(hsa_queue_create(gpu_agent.get_hsa_agent(),
                                      1024,
                                      HSA_QUEUE_TYPE_SINGLE,
                                      nullptr,
                                      nullptr,
                                      UINT32_MAX,
                                      UINT32_MAX,
                                      &queue),
                     HSA_STATUS_SUCCESS);

            auto kern_pkt  = gen_kernel_pkt(kernel_handle);
            auto inst_pkts = pkt_constructor.construct_packet(get_api_table(), get_ext_table());
            inst_pkts->packets.start_packet.header = header_pkt(HSA_PACKET_TYPE_VENDOR_SPECIFIC);
            inst_pkts->packets.start_packet.completion_signal.handle = 0;
            inst_pkts->packets.stop_packet.header = header_pkt(HSA_PACKET_TYPE_VENDOR_SPECIFIC);
            inst_pkts->packets.read_packet.completion_signal.handle = 0;
            inst_pkts->packets.read_packet.header = header_pkt(HSA_PACKET_TYPE_VENDOR_SPECIFIC);

            std::vector<rocprofiler_packet> packets;
            packets.emplace_back().ext_amd_aql_pm4 = inst_pkts->packets.start_packet;
            packets.emplace_back()                 = kern_pkt;
            packets.emplace_back().ext_amd_aql_pm4 = inst_pkts->packets.read_packet;
            packets.emplace_back().ext_amd_aql_pm4 = inst_pkts->packets.stop_packet;

            // Insert barriers for all packets
            auto blocked_packets = [&]() {
                std::vector<rocprofiler_packet> blocked;
                for(auto& pkt : packets)
                {
                    rocprofiler_packet barrier{};
                    hsa_signal_t       block_signal;
                    hsa_signal_create(1, 0, nullptr, &block_signal);
                    pkt.ext_amd_aql_pm4.completion_signal.handle = block_signal.handle;
                    blocked.push_back(pkt);

                    barrier.barrier_and.header        = header_pkt(HSA_PACKET_TYPE_BARRIER_AND);
                    barrier.barrier_and.dep_signal[0] = block_signal;
                    barrier.barrier_and.completion_signal.handle = block_signal.handle;
                    blocked.push_back(barrier);
                }
                return blocked;
            }();

            CHECK(inst_pkts);

            for(size_t i = 0; i < iter_count; i++)
            {
                for(auto& pkt : blocked_packets)
                {
                    hsa_signal_store_screlease(pkt.ext_amd_aql_pm4.completion_signal, 1);
                }

                for(auto& pkt : blocked_packets)
                {
                    ::submitPacket(queue, (const void*) &pkt.ext_amd_aql_pm4);
                }
                hsa_signal_wait_relaxed(blocked_packets.back().ext_amd_aql_pm4.completion_signal,
                                        HSA_SIGNAL_CONDITION_EQ,
                                        -1,
                                        UINT32_MAX,
                                        HSA_WAIT_STATE_ACTIVE);

                ROCP_INFO << "Processing Next...";
                auto decoded_pkt = counters::EvaluateAST::read_pkt(&pkt_constructor, *inst_pkts);
                CHECK(!decoded_pkt.empty());
                ROCP_INFO << "Decoded Packet:";
                for(const auto& [id, data_vec] : decoded_pkt)
                {
                    ROCP_INFO << fmt::format("\t[{} = {}]", id, fmt::join(data_vec, ","));
                }

                std::vector<std::unique_ptr<std::vector<rocprofiler_record_counter_t>>> cache;
                auto* ret = counter_ast.evaluate(decoded_pkt, cache);
                CHECK(!ret->empty());
                ROCP_INFO << fmt::format(
                    "Final Decoded Counter Values: {} (iter={})", fmt::join(*ret, ","), i);

                CHECK_EQ(ret->size(), min_expected_values.size());
                size_t pos = 0;
                for(const auto& v : min_expected_values)
                {
                    CHECK_GE(ret->at(pos).counter_value, v);
                    pos++;
                }
            }

            std::set<uint64_t> signals_deleted;
            for(auto& pkt : packets)
            {
                if(signals_deleted.find(pkt.ext_amd_aql_pm4.completion_signal.handle) ==
                   signals_deleted.end())
                {
                    hsa_signal_destroy(pkt.ext_amd_aql_pm4.completion_signal);
                    signals_deleted.insert(pkt.ext_amd_aql_pm4.completion_signal.handle);
                }
            }
            test_ran = true;
        }

        CHECK_EQ(hipFree(gpuMem), hipSuccess);

        CHECK(test_ran);

        registration::set_init_status(1);
        registration::finalize();
    }
};

TEST_F(device_counting_service_test, sync_counters) { test_run(); }
TEST_F(device_counting_service_test, async_counters) { test_run(ROCPROFILER_COUNTER_FLAG_ASYNC); }

TEST(profiler_ioctl_request, version_1_22_uses_legacy_request)
{
    EXPECT_EQ(counters::get_profiler_ioctl_request_for_version(1, 22),
              static_cast<unsigned long>(AMDKFD_IOC_PROFILER));
}

TEST(profiler_ioctl_request, version_1_23_uses_mainline_request)
{
    EXPECT_EQ(counters::get_profiler_ioctl_request_for_version(1, 23),
              static_cast<unsigned long>(AMDKFD_IOWR(0x28, struct kfd_ioctl_profiler_args)));
}

TEST(profiler_ioctl_request, version_2_0_uses_mainline_request)
{
    EXPECT_EQ(counters::get_profiler_ioctl_request_for_version(2, 0),
              static_cast<unsigned long>(AMDKFD_IOWR(0x28, struct kfd_ioctl_profiler_args)));
}

// WSL2/DXG does not expose KFD: the KFD-only device lock and PTL controls must degrade to
// "unsupported" so PMC collection continues without them.
TEST(profiler_ioctl_request, no_kfd_device_lock_and_ptl_unavailable)
{
    if(!platform::wsl::is_available()) GTEST_SKIP() << "not running under WSL2/DXG";

    rocprofiler_agent_t agent{};
    agent.gpu_id = 1;

    EXPECT_EQ(pc_sampling::ioctl::get_kfd_fd(), -1);
    EXPECT_FALSE(counters::counter_collection_has_device_lock());
    EXPECT_FALSE(counters::ptl_control_supported());
    EXPECT_EQ(counters::counter_collection_device_lock(&agent, true),
              ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE);
    EXPECT_EQ(counters::counter_collection_device_unlock(&agent),
              ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE);
    EXPECT_EQ(counters::counter_collection_ptl_disable(&agent),
              ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE);
    EXPECT_EQ(counters::counter_collection_ptl_enable(&agent),
              ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE);
}

TEST_F(device_counting_service_test, sync_grbm_verify)
{
    test_run(ROCPROFILER_COUNTER_FLAG_NONE, {"GRBM_COUNT"}, 50000);
    auto local_recs = global_recs().rlock([](const auto& data) { return data; });
    ROCP_INFO << local_recs.size();
    if(zero_counter_in_auto_mode(local_recs))
        GTEST_SKIP() << "Zero counters with AMDSMI_DEV_PERF_LEVEL_AUTO";

    for(const auto& val : local_recs)
    {
        rocprofiler_counter_id_t id;
        rocprofiler_query_record_counter_id(val.id, &id);
        rocprofiler_counter_info_v0_t info;
        rocprofiler_query_counter_info(id, ROCPROFILER_COUNTER_INFO_VERSION_0, &info);
        ROCP_INFO << fmt::format("Name: {} Counter value: {}", info.name, val.counter_value);
        EXPECT_GT(val.counter_value, 0.0);
    }
}

TEST_F(device_counting_service_test, sync_without_application_dispatches_is_device_scoped)
{
    device_counting_run_options options{};
    options.test_metrics          = {"GRBM_COUNT"};
    options.delay                 = 50000;
    options.sample_count          = 2;
    options.kernel_dispatch_count = 0;
    options.sample_before_work    = true;
    options.capture_sync_samples  = true;
    test_run(options);

    auto samples = global_sync_samples().rlock([](const auto& data) { return data; });
    ASSERT_FALSE(samples.empty());
    auto all_records = std::vector<rocprofiler_counter_record_t>{};
    for(const auto& sample : samples)
    {
        ASSERT_FALSE(sample.records.empty());
        for(const auto& record : sample.records)
        {
            EXPECT_EQ(record.agent_id.handle, sample.expected_agent_id.handle);
            EXPECT_EQ(record.dispatch_id, 0);
        }
        all_records.insert(all_records.end(), sample.records.begin(), sample.records.end());
    }
    ASSERT_EQ(samples.size() % 2, 0);
    if(zero_counter_in_auto_mode(all_records))
        GTEST_SKIP() << "Zero counters with AMDSMI_DEV_PERF_LEVEL_AUTO";

    for(const auto& record : all_records)
        EXPECT_GT(record.counter_value, 0.0);
    for(size_t index = 0; index < samples.size(); index += 2)
    {
        std::unordered_map<rocprofiler_counter_instance_id_t, double> before;
        for(const auto& record : samples.at(index).records)
            ASSERT_TRUE(before.emplace(record.id, record.counter_value).second);

        bool increased = false;
        for(const auto& record : samples.at(index + 1).records)
        {
            auto position = before.find(record.id);
            ASSERT_NE(position, before.end());
            EXPECT_GE(record.counter_value, position->second);
            increased = increased || record.counter_value > position->second;
            before.erase(position);
        }
        EXPECT_TRUE(before.empty());
        EXPECT_TRUE(increased);
    }
    EXPECT_EQ(global_dispatch_header_count().load(std::memory_order_relaxed), 0);
}

TEST_F(device_counting_service_test, invalid_context_is_rejected)
{
    EXPECT_EQ(rocprofiler_sample_device_counting_service(ROCPROFILER_CONTEXT_NONE,
                                                         {.value = 1},
                                                         ROCPROFILER_COUNTER_FLAG_NONE,
                                                         nullptr,
                                                         nullptr),
              ROCPROFILER_STATUS_ERROR_CONTEXT_NOT_FOUND);
}

TEST_F(device_counting_service_test, sampling_before_context_start_is_rejected)
{
    auto registration_scope = device_counting_registration_scope{};
    auto context            = rocprofiler_context_id_t{};
    ASSERT_EQ(rocprofiler_create_context(&context), ROCPROFILER_STATUS_SUCCESS);

    EXPECT_EQ(rocprofiler_sample_device_counting_service(
                  context, {.value = 1}, ROCPROFILER_COUNTER_FLAG_NONE, nullptr, nullptr),
              ROCPROFILER_STATUS_ERROR_CONTEXT_NOT_STARTED);
}

TEST_F(device_counting_service_test, async_with_immediate_output_is_invalid)
{
    auto                  registration_scope = device_counting_registration_scope{};
    argument_test_context state{};
    bool                  configured = false;
    configure_argument_test_context(state, "GRBM_COUNT", configured);
    if(!configured) GTEST_SKIP() << "GRBM_COUNT is not available on any supported agent";
    ASSERT_EQ(rocprofiler_start_context(state.context), ROCPROFILER_STATUS_SUCCESS);

    std::array<rocprofiler_counter_record_t, 1> output{};
    output.front().counter_value = -1.0;
    size_t output_count          = output.size();
    EXPECT_EQ(rocprofiler_sample_device_counting_service(state.context,
                                                         {.value = 1},
                                                         ROCPROFILER_COUNTER_FLAG_ASYNC,
                                                         output.data(),
                                                         &output_count),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(output.front().counter_value, -1.0);

    EXPECT_EQ(rocprofiler_stop_context(state.context), ROCPROFILER_STATUS_SUCCESS);
}

TEST_F(device_counting_service_test, immediate_output_requires_record_count)
{
    auto                  registration_scope = device_counting_registration_scope{};
    argument_test_context state{};
    bool                  configured = false;
    configure_argument_test_context(state, "GRBM_COUNT", configured);
    if(!configured) GTEST_SKIP() << "GRBM_COUNT is not available on any supported agent";
    ASSERT_EQ(rocprofiler_start_context(state.context), ROCPROFILER_STATUS_SUCCESS);

    std::array<rocprofiler_counter_record_t, 1> output{};
    output.front().counter_value = -1.0;
    EXPECT_EQ(
        rocprofiler_sample_device_counting_service(
            state.context, {.value = 1}, ROCPROFILER_COUNTER_FLAG_NONE, output.data(), nullptr),
        ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(output.front().counter_value, -1.0);

    EXPECT_EQ(rocprofiler_stop_context(state.context), ROCPROFILER_STATUS_SUCCESS);
}

TEST_F(device_counting_service_test, zero_immediate_output_capacity_reports_out_of_resources)
{
    auto                  registration_scope = device_counting_registration_scope{};
    argument_test_context state{};
    bool                  configured = false;
    configure_argument_test_context(state, "GRBM_COUNT", configured);
    if(!configured) GTEST_SKIP() << "GRBM_COUNT is not available on any supported agent";
    ASSERT_EQ(rocprofiler_start_context(state.context), ROCPROFILER_STATUS_SUCCESS);

    std::array<rocprofiler_counter_record_t, 1> output{};
    output.front().counter_value = -1.0;
    size_t output_count          = 0;
    EXPECT_EQ(rocprofiler_sample_device_counting_service(state.context,
                                                         {.value = 1},
                                                         ROCPROFILER_COUNTER_FLAG_NONE,
                                                         output.data(),
                                                         &output_count),
              ROCPROFILER_STATUS_ERROR_OUT_OF_RESOURCES);
    EXPECT_EQ(output.front().counter_value, -1.0);

    EXPECT_EQ(rocprofiler_stop_context(state.context), ROCPROFILER_STATUS_SUCCESS);
}

TEST_F(device_counting_service_test, undersized_immediate_output_reports_required_count)
{
    auto                  registration_scope = device_counting_registration_scope{};
    argument_test_context state{};
    bool                  configured = false;
    configure_argument_test_context(state, "SQ_WAVES", configured);
    if(!configured) GTEST_SKIP() << "SQ_WAVES is not available on any supported agent";

    auto info = rocprofiler_counter_info_v1_t{};
    ASSERT_EQ(
        rocprofiler_query_counter_info(state.counter, ROCPROFILER_COUNTER_INFO_VERSION_1, &info),
        ROCPROFILER_STATUS_SUCCESS);

    const size_t expected_record_count = info.dimensions_instances_count;
    if(expected_record_count < 2)
        GTEST_SKIP() << "SQ_WAVES produces " << expected_record_count
                     << " records; at least 2 are required";
    ASSERT_EQ(rocprofiler_start_context(state.context), ROCPROFILER_STATUS_SUCCESS);

    std::vector<rocprofiler_counter_record_t> short_output(expected_record_count - 1);
    for(auto& record : short_output)
        record.counter_value = -1.0;
    size_t required_count = short_output.size();
    ASSERT_EQ(rocprofiler_sample_device_counting_service(state.context,
                                                         {.value = 1},
                                                         ROCPROFILER_COUNTER_FLAG_NONE,
                                                         short_output.data(),
                                                         &required_count),
              ROCPROFILER_STATUS_ERROR_OUT_OF_RESOURCES);
    ASSERT_EQ(required_count, expected_record_count);
    EXPECT_TRUE(std::all_of(short_output.begin(), short_output.end(), [](const auto& record) {
        return record.counter_value == -1.0;
    }));

    std::vector<rocprofiler_counter_record_t> output(required_count);
    size_t                                    output_count = output.size();
    ASSERT_EQ(rocprofiler_sample_device_counting_service(state.context,
                                                         {.value = 2},
                                                         ROCPROFILER_COUNTER_FLAG_NONE,
                                                         output.data(),
                                                         &output_count),
              ROCPROFILER_STATUS_SUCCESS);
    EXPECT_EQ(output_count, required_count);
    for(size_t i = 0; i < output_count; ++i)
    {
        EXPECT_EQ(output.at(i).agent_id.handle, state.agent.handle);
        EXPECT_EQ(output.at(i).dispatch_id, 0);
    }

    EXPECT_EQ(rocprofiler_stop_context(state.context), ROCPROFILER_STATUS_SUCCESS);
}

TEST_F(device_counting_service_test, duplicate_agent_configuration_is_invalid)
{
    auto                  registration_scope = device_counting_registration_scope{};
    argument_test_context state{};
    bool                  configured = false;
    configure_argument_test_context(state, "GRBM_COUNT", configured);
    if(!configured) GTEST_SKIP() << "GRBM_COUNT is not available on any supported agent";

    EXPECT_EQ(rocprofiler_configure_device_counting_service(state.context,
                                                            rocprofiler_buffer_id_t{.handle = 0},
                                                            state.agent,
                                                            set_argument_test_profile,
                                                            &state),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);
}

TEST_F(device_counting_service_test, sampling_while_finalizing_is_rejected)
{
    auto                  registration_scope = device_counting_registration_scope{};
    argument_test_context state{};
    bool                  configured = false;
    configure_argument_test_context(state, "GRBM_COUNT", configured);
    if(!configured) GTEST_SKIP() << "GRBM_COUNT is not available on any supported agent";
    ASSERT_EQ(rocprofiler_start_context(state.context), ROCPROFILER_STATUS_SUCCESS);

    registration::set_fini_status(-1);
    auto status = rocprofiler_sample_device_counting_service(
        state.context, {.value = 1}, ROCPROFILER_COUNTER_FLAG_NONE, nullptr, nullptr);
    registration::set_fini_status(0);
    EXPECT_EQ(status, ROCPROFILER_STATUS_ERROR_FINALIZED);

    EXPECT_EQ(rocprofiler_stop_context(state.context), ROCPROFILER_STATUS_SUCCESS);
}

TEST_F(device_counting_service_test, multiple_agents_are_isolated_and_foreign_profile_is_rejected)
{
    hsa_init();
    registration::init_logging();
    registration::set_init_status(-1);
    context::push_client(1);
    auto registration_cleanup = common::scope_destructor{[]() {
        registration::set_init_status(1);
        context::pop_client(1);
    }};
    test_init();
    counters::device_counting_service_hsa_registration();

    std::vector<const hsa::AgentCache*> agents;
    for(const auto& [_, agent] : hsa::get_queue_controller()->get_supported_agents())
        agents.emplace_back(&agent);
    if(agents.size() < 2)
    {
        GTEST_SKIP() << "Two GPU agents are required";
    }
    agents.resize(2);

    struct agent_state
    {
        rocprofiler_agent_id_t          agent          = {};
        rocprofiler_context_id_t        context        = {};
        rocprofiler_counter_config_id_t profile        = {};
        rocprofiler_status_t            profile_status = ROCPROFILER_STATUS_ERROR;
    };
    auto set_profile = [](rocprofiler_context_id_t context_id,
                          rocprofiler_agent_id_t,
                          rocprofiler_device_counting_agent_cb_t set_config,
                          void*                                  user_data) {
        auto* state           = static_cast<agent_state*>(user_data);
        state->profile_status = set_config(context_id, state->profile);
    };

    std::array<agent_state, 2> states{};
    for(size_t index = 0; index < states.size(); ++index)
    {
        const auto& agent   = *agents.at(index);
        auto        metrics = findDeviceMetrics(agent, {"GRBM_COUNT"});
        ASSERT_EQ(metrics.size(), 1);
        ASSERT_TRUE(agent.get_rocp_agent());

        auto& state     = states.at(index);
        state.agent     = agent.get_rocp_agent()->id;
        auto counter_id = rocprofiler_counter_id_t{.handle = metrics.front().id()};
        ROCPROFILER_CALL(rocprofiler_create_context(&state.context), "context creation failed");
        ROCPROFILER_CALL(
            rocprofiler_create_counter_config(state.agent, &counter_id, 1, &state.profile),
            "profile creation failed");
        ROCPROFILER_CALL(
            rocprofiler_configure_device_counting_service(state.context,
                                                          rocprofiler_buffer_id_t{.handle = 0},
                                                          state.agent,
                                                          set_profile,
                                                          &state),
            "device service configuration failed");
        agent::get_agent_cache(agent.get_rocp_agent())
            ->init_device_counting_service_queue(get_api_table(), get_ext_table());
    }

    for(auto& state : states)
    {
        ASSERT_EQ(rocprofiler_start_context(state.context), ROCPROFILER_STATUS_SUCCESS);
        EXPECT_EQ(state.profile_status, ROCPROFILER_STATUS_SUCCESS);
    }
    for(auto& state : states)
    {
        std::vector<rocprofiler_counter_record_t> records(10000);
        size_t                                    record_count = records.size();
        ASSERT_EQ(rocprofiler_sample_device_counting_service(state.context,
                                                             {.value = state.agent.handle},
                                                             ROCPROFILER_COUNTER_FLAG_NONE,
                                                             records.data(),
                                                             &record_count),
                  ROCPROFILER_STATUS_SUCCESS);
        ASSERT_GT(record_count, 0);
        for(size_t index = 0; index < record_count; ++index)
            EXPECT_EQ(records.at(index).agent_id.handle, state.agent.handle);
    }
    for(auto& state : states)
        EXPECT_EQ(rocprofiler_stop_context(state.context), ROCPROFILER_STATUS_SUCCESS);

    agent_state mismatch{};
    mismatch.agent   = states.front().agent;
    mismatch.profile = states.back().profile;
    ROCPROFILER_CALL(rocprofiler_create_context(&mismatch.context), "context creation failed");
    ROCPROFILER_CALL(
        rocprofiler_configure_device_counting_service(mismatch.context,
                                                      rocprofiler_buffer_id_t{.handle = 0},
                                                      mismatch.agent,
                                                      set_profile,
                                                      &mismatch),
        "mismatch service configuration failed");
    // The mismatched agent is skipped rather than rejected, so the start still
    // succeeds and the context has to be stopped again.
    auto mismatch_start = rocprofiler_start_context(mismatch.context);
    EXPECT_EQ(mismatch.profile_status, ROCPROFILER_STATUS_ERROR_AGENT_MISMATCH);
    ASSERT_EQ(mismatch_start, ROCPROFILER_STATUS_SUCCESS);
    EXPECT_EQ(rocprofiler_stop_context(mismatch.context), ROCPROFILER_STATUS_SUCCESS);
}

TEST_F(device_counting_service_test, sync_gpu_util_verify)
{
    test_run(ROCPROFILER_COUNTER_FLAG_NONE, {"GPU_UTIL"}, 50000);
    auto local_recs = global_recs().rlock([](const auto& data) { return data; });
    ROCP_INFO << local_recs.size();
    if(zero_counter_in_auto_mode(local_recs))
        GTEST_SKIP() << "Zero counters with AMDSMI_DEV_PERF_LEVEL_AUTO";

    for(const auto& val : local_recs)
    {
        rocprofiler_counter_id_t id;
        rocprofiler_query_record_counter_id(val.id, &id);
        rocprofiler_counter_info_v0_t info;
        rocprofiler_query_counter_info(id, ROCPROFILER_COUNTER_INFO_VERSION_0, &info);
        ROCP_INFO << fmt::format("Name: {} Counter value: {}", info.name, val.counter_value);
        EXPECT_GT(val.counter_value, 0.0);
    }
}

TEST_F(device_counting_service_test, sync_accumulate_and_reduce_metrics)
{
    device_counting_run_options options{};
    options.test_metrics           = {"MeanOccupancyPerActiveCU", "MeanOccupancyPerCU"};
    options.delay                  = 50000;
    options.kernel_dispatch_count  = 32;
    options.require_positive_value = true;
    options.required_expression    = "accumulate(";
    test_run(options);
}

TEST_F(device_counting_service_test, sync_sq_waves_verify)
{
    device_counting_run_options options{};
    options.test_metrics          = {"SQ_WAVES_sum"};
    options.delay                 = 50000;
    options.kernel_dispatch_count = 5;
    test_run(options);

    auto local_recs = global_recs().rlock([](const auto& data) { return data; });
    ROCP_INFO << local_recs.size();
    ASSERT_FALSE(local_recs.empty());
    if(zero_counter_in_auto_mode(local_recs))
        GTEST_SKIP() << "Zero counters with AMDSMI_DEV_PERF_LEVEL_AUTO";

    for(const auto& val : local_recs)
    {
        rocprofiler_counter_id_t id;
        rocprofiler_query_record_counter_id(val.id, &id);
        rocprofiler_counter_info_v0_t info;
        rocprofiler_query_counter_info(id, ROCPROFILER_COUNTER_INFO_VERSION_0, &info);
        ROCP_INFO << fmt::format("Name: {} Counter value: {}", info.name, val.counter_value);
        EXPECT_GT(val.counter_value, 0.0);
        EXPECT_EQ(val.dispatch_id, 0);
    }
}

TEST_F(device_counting_service_test, sync_sq_waves_verify_non_intercept)
{
    // If this test fails, device counters will not be read correctly by a system-wide profiler
    // daemon.
    if(!counters::counter_collection_has_device_lock())
    {
        ROCP_INFO << "Unsupported kernel driver version, skipping test";
        GTEST_SKIP();
    }

    ROCP_WARNING << "Running non-intercept test";
    test_run(ROCPROFILER_COUNTER_FLAG_NONE, {"SQ_WAVES_sum"}, 50000, true);
    auto local_recs = global_recs().rlock([](const auto& data) { return data; });
    ROCP_INFO << local_recs.size();

    for(const auto& val : local_recs)
    {
        rocprofiler_counter_id_t id;
        rocprofiler_query_record_counter_id(val.id, &id);
        rocprofiler_counter_info_v0_t info;
        rocprofiler_query_counter_info(id, ROCPROFILER_COUNTER_INFO_VERSION_0, &info);
        ROCP_INFO << fmt::format("Name: {} Counter value: {}", info.name, val.counter_value);
        EXPECT_GT(val.counter_value, 0.0);
    }
}

TEST_F(device_counting_service_test, raw_sq_waves_verify)
{
    check_raw_aql_packets("SQ_WAVES_sum", 1000, {1.0});
}
