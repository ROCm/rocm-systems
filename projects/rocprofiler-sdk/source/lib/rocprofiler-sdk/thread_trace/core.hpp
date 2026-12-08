// MIT License
//
// Copyright (c) 2024-2025 Advanced Micro Devices, Inc. All rights reserved.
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

#pragma once

#include "lib/rocprofiler-sdk/context/correlation_id.hpp"
#include "lib/rocprofiler-sdk/hsa/agent_cache.hpp"
#include "lib/rocprofiler-sdk/hsa/aql_packet.hpp"
#include "lib/rocprofiler-sdk/hsa/queue.hpp"
#include "lib/rocprofiler-sdk/thread_trace/code_object.hpp"
#include "lib/rocprofiler-sdk/thread_trace/hsa_util.hpp"

#include <rocprofiler-sdk/experimental/thread_trace.h>
#include <rocprofiler-sdk/intercept_table.h>
#include <rocprofiler-sdk/cxx/hash.hpp>
#include <rocprofiler-sdk/cxx/operators.hpp>

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <thread>
#include <utility>
#include <vector>

namespace rocprofiler
{
namespace thread_trace
{
struct trace_claim_t;

/// Collection of user-provided knobs that steer an ATT capture session.
/// The struct mirrors the public C API parameters and is validated before any
/// hardware programming happens.
struct thread_trace_parameter_pack
{
    rocprofiler_thread_trace_dispatch_callback_t    dispatch_cb_fn{nullptr};
    rocprofiler_thread_trace_shader_data_callback_t shader_cb_fn{nullptr};
    rocprofiler_user_data_t                         callback_userdata{};

    // Parameters
    uint8_t  target_cu          = 1;
    uint8_t  simd_select        = DEFAULT_SIMD;
    uint8_t  perfcounter_ctrl   = 0;
    uint64_t shader_engine_mask = DEFAULT_SE_MASK;
    uint64_t buffer_size        = DEFAULT_BUFFER_SIZE;
    uint64_t perf_exclude_mask  = 0;
    bool     no_detail_simd     = false;
    bool     exec_mask_trace    = false;
    /// Number of CPU staging buffers in the producer/consumer pipeline.
    /// 1 = single buffer (synchronous, no async copy).
    /// Values >= 3 enable the async copy pipeline. 2 is rejected at the API layer.
    size_t num_buffers = 1;

    rocprofiler_thread_trace_resource_mode_t resource_mode =
        ROCPROFILER_THREAD_TRACE_PARAMETER_RESOURCE_MODE_CODE_OBJECT;

    bool bSerialize = false;

    // GFX9 Only
    std::vector<std::pair<uint32_t, uint32_t>> perfcounters{};

    static constexpr size_t DEFAULT_SIMD        = 0xF;
    static constexpr size_t DEFAULT_SE_MASK     = 0x1;
    static constexpr size_t DEFAULT_BUFFER_SIZE = 0x8000000;

    /// Ensures the provided parameters match the hardware contract and public API.
    bool are_params_valid() const;
};

class ThreadTracerAgent
{
    using code_object_id_t = uint64_t;

public:
    /// Owns context-specific ATT packets and retains the agent's shared resources.
    ThreadTracerAgent(thread_trace_parameter_pack _params, rocprofiler_agent_id_t);
    virtual ~ThreadTracerAgent();

    /// Register the provided code object so trace markers have symbol context.
    void load_codeobj(code_object_id_t id, uint64_t addr, uint64_t size);
    /// Remove a previously registered code object.
    void unload_codeobj(code_object_id_t id);

    /// Acquire a copy of the control packet bundle for a dispatch boundary.
    std::unique_ptr<hsa::TraceControlAQLPacket> get_start_packet(
        std::shared_ptr<const trace_claim_t> claim);
    /// Relay data buffers produced by the ATT to the user-mode callback.
    void read_dispatch(const hsa::TraceControlAQLPacket& packet, rocprofiler_user_data_t data);
    /// Deliver the completed single-buffer device capture.
    void iterate_data();

    thread_trace_parameter_pack  params;
    const rocprofiler_agent_id_t agent_id;

    const auto* get_control_packet() const { return control_packet.get(); }

    /// Start the trace and spawn helper threads when triple buffering is used.
    signal_ptr_t start_thread_trace(std::shared_ptr<std::atomic<int>> running_flag);
    /// Stop the trace and flush the outstanding hardware packets.
    signal_ptr_t stop_thread_trace();

private:
    /// Allocate GPU resources once the configured initialization event occurs.
    void initialize_resources();
    void iterate_data(aqlprofile_handle_t handle, rocprofiler_user_data_t data);
    /// Start with trace_resources_mut held and resources already initialized.
    signal_ptr_t start_thread_trace_locked();

    std::unique_ptr<hsa::TraceControlAQLPacket> make_control_packet() const;

    uint32_t num_shader_engines = 0;

    std::weak_ptr<const dispatch_trace_t>       dispatches;
    std::unique_ptr<hsa::TraceControlAQLPacket> device_capture;
    std::mutex                                  trace_resources_mut{};

    std::unique_ptr<hsa::TraceControlAQLPacket>           control_packet{nullptr};
    std::unique_ptr<code_object::CodeobjCallbackRegistry> codeobj_reg{nullptr};

    std::vector<std::thread>           workers;
    std::shared_ptr<std::atomic<int>>  worker_flag{nullptr};
};

enum class trace_kind
{
    dispatch,
    device
};

class ThreadTraceService
{
public:
    ThreadTraceService(rocprofiler_context_id_t context, trace_kind kind)
    : context_id{context}
    , kind{kind}
    {}

    bool is_dispatch() const { return kind == trace_kind::dispatch; }
    bool requires_queue_intercept(std::optional<rocprofiler_agent_id_t> agent = {}) const;
    rocprofiler_status_t add_agent(rocprofiler_agent_id_t agent, thread_trace_parameter_pack pack);

    rocprofiler_status_t claim_agents();
    void                 release_claimed_agents();
    void                 start_device();
    void                 stop_context();
    void                 resource_init();
    void                 resource_deinit();

    static hsa::write_packet_t pre_kernel_call(const rocprofiler_kernel_dispatch_info_t& dispatch,
                                               rocprofiler_user_data_t*                  data,
                                               const context::correlation_id* correlation);
    static void                post_kernel_call(const hsa::TraceControlAQLPacket& packet,
                                                rocprofiler_user_data_t           user_data);
    const auto&                get_agents() const { return agents; }

private:
    using claims_t = std::vector<std::shared_ptr<trace_claim_t>>;
    claims_t close_admission();

    const rocprofiler_context_id_t context_id;
    const trace_kind               kind;
    // Configuration and GPU ownership share the admission mutex. Resource initialization
    // takes a snapshot so constructing queues or registering code objects never holds it.
    claims_t                                                             claims;
    std::map<rocprofiler_agent_id_t, thread_trace_parameter_pack>        params;
    std::map<rocprofiler_agent_id_t, std::unique_ptr<ThreadTracerAgent>> agents;
    mutable std::shared_mutex                                            agents_mut;
    std::shared_ptr<std::atomic<int>>                                    device_run;
};

/// Install the thread trace service for newly created contexts (builds per-agent
/// resources; does not program hardware).
void
initialize(HsaApiTable* table);

/// Replay start_context() for device thread trace contexts requested before
/// hsa_init(). Must be called after the HSA queue infrastructure is initialized
/// (see registration.cpp), not from initialize().
void
start_active_contexts();

/// Tear down shared resources when the runtime shuts down.
void
finalize();

}  // namespace thread_trace
}  // namespace rocprofiler
