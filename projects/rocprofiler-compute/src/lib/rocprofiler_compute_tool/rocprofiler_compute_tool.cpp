// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT

#include "rocprofiler_compute_tool.h"

#include "agent_writer.h"
#include "counters_writer.h"
#include "dispatch_writer.h"
#include "input_parameters.h"
#include "kernel_symbols_writer.h"
#include "marker_writer.h"
#include "output_registry.h"
#include "sdk_callbacks.h"
#include "sdk_wrapper.h"

// ROCm 7.0 and older have no attach support, so this header may be missing.
#if __has_include(<rocprofiler-sdk/experimental/registration.h>)
#    include <rocprofiler-sdk/experimental/registration.h>
#endif

#include <unistd.h>

#include <array>
#include <atomic>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>

using namespace rocprofiler_compute_tool;

// rocprof-compute uses this tool in two ways:
// - Launch: rocprof-compute starts the application, and the tool is loaded with it.
// - Attach: the application is already running, and the SDK loads the tool into it.
//
// An attach can be followed by:
// - Detach: the tool stops collecting and writes its data. The SDK does not unload
//   it, so the tool stays in the application until the application exits.
// - Re-attach: a later attach to the same application. The SDK does not load the
//   tool again, so the tool reads its new settings from the environment.

namespace
{
/// What the SDK accepts only once, in tool_init. A re-attach cannot change it.
struct sdk_setup_t
{
    bool           collect_counters{false};
    bool           trace_markers{false};
    PcSamplingMode pc_sampling_mode{PcSamplingMode::Disabled};
    uint64_t       pc_sampling_interval{0};
};

bool operator!=(const sdk_setup_t& lhs, const sdk_setup_t& rhs)
{
    // A new field does not compile here until it is compared too.
    const auto& [lhs_counters, lhs_markers, lhs_mode, lhs_interval] = lhs;
    const auto& [rhs_counters, rhs_markers, rhs_mode, rhs_interval] = rhs;
    return std::tie(lhs_counters, lhs_markers, lhs_mode, lhs_interval) !=
           std::tie(rhs_counters, rhs_markers, rhs_mode, rhs_interval);
}
}  // namespace

// Heap-allocated and never destroyed on purpose: rocprofiler-sdk calls our
// callbacks and tool_fini from its own _dl_fini, after this library's static
// destructors would have freed them. Process lifetime avoids a teardown
// use-after-destruction.
static std::shared_ptr<InputParameters>& g_input_parameters = *new std::shared_ptr<InputParameters>(
    std::make_shared<EnvInputParameters>());
static std::shared_ptr<SdkWrapper>& g_sdk_wrapper = *new std::shared_ptr<SdkWrapper>(
    std::make_shared<SdkWrapperImpl>());
static std::shared_ptr<SdkCallbacks>& g_sdk_callbacks = *new std::shared_ptr<SdkCallbacks>(
    std::make_shared<SdkCallbacksImpl>(g_sdk_wrapper));
static std::shared_ptr<rocprofiler_tool_configure_result_t>& g_cfg =
    *new std::shared_ptr<rocprofiler_tool_configure_result_t>();
static std::unique_ptr<tool_data_t>& g_tool_data       = *new std::unique_ptr<tool_data_t>();
static OutputRegistry&               g_output_registry = *new OutputRegistry{};
static std::atomic<bool>             g_tool_shutting_down{false};
static std::atomic<bool>             g_hsa_intercept_done{false};
static sdk_setup_t                   g_sdk_setup;
// The application can exit during a detach, so tool_detach and tool_fini can run at the
// same time.
static std::mutex g_output_mutex;

void test_knobs::set_input_parameters(const std::shared_ptr<InputParameters>& input_parameters)
{
    g_input_parameters = input_parameters;
}

void test_knobs::set_sdk_wrapper(const std::shared_ptr<SdkWrapper>& sdk_wrapper)
{
    g_sdk_wrapper   = sdk_wrapper;
    g_sdk_callbacks = std::make_shared<SdkCallbacksImpl>(g_sdk_wrapper);
}

bool test_knobs::replace_writer(std::string_view name, const std::shared_ptr<OutputWriter>& writer)
{
    return g_output_registry.replace_writer(name, writer);
}

void test_knobs::reset_cfg()
{
    g_cfg.reset();
    g_tool_data.reset();
    g_output_registry.reset();
    g_tool_shutting_down.store(false, std::memory_order_release);
    g_hsa_intercept_done.store(false, std::memory_order_release);
    g_sdk_setup = {};
}

static std::string generate_output_filename(std::string_view output_path, std::string_view suffix)
{
    const auto filename = std::to_string(getpid()) + std::string{suffix};
    return (std::filesystem::path{std::string{output_path}} / filename).string();
}

static std::string generate_output_directory(std::string_view output_path, std::string_view directory_name)
{
    return (std::filesystem::path{std::string{output_path}} /
            std::filesystem::path{std::string{directory_name}})
        .string();
}

/// Sets the paths of the output files, from the current output folder.
static void set_output_paths(tool_data_t& tool_data)
{
    const auto output_path = g_input_parameters->get_output_path();
    tool_data.output_filename = generate_output_filename(output_path, CsvCountersWriter::kFileSuffix);
    tool_data.dispatch_filename = generate_output_filename(output_path, DispatchWriter::kFileSuffix);
    tool_data.kernel_symbols_filename = generate_output_filename(output_path,
                                                                 KernelSymbolsWriter::kFileSuffix);
    tool_data.agents_filename  = generate_output_filename(output_path, AgentWriter::kFileSuffix);
    tool_data.markers_filename = generate_output_filename(output_path, MarkerWriter::kFileSuffix);
    tool_data.pc_sampling->set_output_paths(generate_output_filename(output_path, kPcSamplesFileSuffix),
                                            generate_output_filename(output_path, "_code_obj_info.json"),
                                            generate_output_directory(output_path, "src"));
}

static sdk_setup_t read_sdk_setup(InputParameters& input_parameters)
{
    return {!input_parameters.get_requested_counters().empty(),
            input_parameters.get_ml_api_trace() == "1",
            parse_pc_sampling_mode(std::string{input_parameters.get_pc_sampling_method()}),
            parse_pc_sampling_interval(input_parameters.get_pc_sampling_interval())};
}

static void read_settings(tool_data_t* tool_data);

static bool is_attach()
{
    return !g_input_parameters->get_attach_pid().empty();
}

/// Runs a part of the setup and returns whether it succeeded. If the setup fails, a
/// launch stops. An attach only prints the error, so the application keeps running.
template<typename Setup>
static bool run_setup(const Setup& setup)
{
    try
    {
        setup();
        return true;
    }
    catch (...)
    {
        if (!is_attach())
            throw;
        std::cerr << "[rocprofiler-compute] ERROR: Failed to set up the attach\n";
        return false;
    }
}

namespace rocprofiler_compute_tool
{
// Services that need the HSA runtime. It starts once HSA loads, because
// starting it earlier deadlocks forked non-GPU processes.
static rocprofiler_context_id_t& get_post_hsa_ctx()
{
    static rocprofiler_context_id_t ctx{0};
    return ctx;
}

// Services that work without the HSA runtime. It starts in tool_init, so
// they also see what happens before HSA loads.
static rocprofiler_context_id_t& get_pre_hsa_ctx()
{
    static rocprofiler_context_id_t ctx{0};
    return ctx;
}

void dispatch_callback(rocprofiler_dispatch_counting_service_data_t dispatch_data,
                       rocprofiler_counter_config_id_t*             config,
                       rocprofiler_user_data_t* /*user_data*/,
                       void* callback_data_args)
{
    g_sdk_callbacks->dispatch_callback(dispatch_data, config, callback_data_args);
}

void record_callback(rocprofiler_dispatch_counting_service_data_t dispatch_data,
                     rocprofiler_counter_record_t*                record_data,
                     size_t                                       record_count,
                     rocprofiler_user_data_t /* user_data */,
                     void* callback_data_args)
{
    g_sdk_callbacks->record_callback(dispatch_data, record_data, record_count, callback_data_args);
}

void tool_tracing_callback(rocprofiler_callback_tracing_record_t record,
                           rocprofiler_user_data_t* /*user_data*/,
                           void* callback_data)
{
    try
    {
        g_sdk_callbacks->tool_tracing_callback(record, callback_data);
    }
    catch (...)
    {
        std::cerr << "[rocprofiler-compute] Failed to record a loaded kernel\n";
    }
}

void kernel_dispatch_callback(rocprofiler_callback_tracing_record_t record,
                              rocprofiler_user_data_t* /*user_data*/,
                              void* callback_data)
{
    g_sdk_callbacks->kernel_dispatch_callback(record, callback_data);
}

void marker_callback(rocprofiler_callback_tracing_record_t record,
                     rocprofiler_user_data_t* /*user_data*/,
                     void* callback_data)
{
    try
    {
        g_sdk_callbacks->marker_callback(record, callback_data);
    }
    catch (...)
    {
        std::cerr << "[rocprofiler-compute] Failed to record a ROCTX marker\n";
    }
}

void pc_sampling_callback(rocprofiler_context_id_t /*context_id*/,
                          rocprofiler_buffer_id_t /*buffer_id*/,
                          rocprofiler_record_header_t** headers,
                          size_t                        num_headers,
                          void*                         callback_data,
                          uint64_t /*drop_count*/)
{
    try
    {
        g_sdk_callbacks->pc_sampling_callback(headers, num_headers, callback_data);
    }
    catch (...)
    {
        std::cerr << "[rocprofiler-compute] Failed to record PC samples\n";
    }
}

rocprofiler_status_t collect_gpu_agents(rocprofiler_agent_version_t /*version*/,
                                        const void** agents,
                                        size_t       num_agents,
                                        void*        user_data)
{
    auto& gpu_agents = *static_cast<std::unordered_map<uint64_t, agent_record_t>*>(user_data);
    for (size_t i = 0; i < num_agents; ++i)
    {
        const auto* agent = static_cast<const rocprofiler_agent_t*>(agents[i]);
        if (agent->type != ROCPROFILER_AGENT_TYPE_GPU)
            continue;

        gpu_agents[agent->id.handle] = agent_record_t{agent->node_id,
                                                      agent->name ? agent->name : "",
                                                      agent->product_name ? agent->product_name : "",
                                                      agent->runtime_visibility.hsa != 0};
    }
    return ROCPROFILER_STATUS_SUCCESS;
}

/// Lists the GPUs that rocprofiler-sdk provides. Logs an error and returns an
/// empty list when the query fails.
std::unordered_map<uint64_t, agent_record_t> query_gpu_agents()
{
    std::unordered_map<uint64_t, agent_record_t> gpu_agents;
    try
    {
        g_sdk_wrapper->query_available_agents(collect_gpu_agents, &gpu_agents);
    }
    catch (const std::exception& error)
    {
        std::cerr << "[rocprofiler-compute] " << error.what() << '\n';
    }
    catch (...)
    {
        std::cerr << "[rocprofiler-compute] Failed to query the GPUs\n";
    }
    return gpu_agents;
}

void record_gpu_agents(tool_data_t* tool_data)
{
    auto                        gpu_agents = query_gpu_agents();
    std::lock_guard<std::mutex> lock(tool_data->mut);
    tool_data->agents = std::move(gpu_agents);
}

void on_hsa_runtime_loaded(rocprofiler_intercept_table_t /*type*/,
                           uint64_t /*lib_version*/,
                           uint64_t /*lib_instance*/,
                           void** /*tables*/,
                           uint64_t /*num_tables*/,
                           void* user_data)
{
    // Defer start_context until HSA loads: it starts HSA worker threads, which
    // would deadlock on fork() in non-GPU LD_PRELOAD'd shells.
    if (g_tool_shutting_down.load(std::memory_order_acquire))
        return;

    if (g_hsa_intercept_done.exchange(true, std::memory_order_acq_rel))
        return;

    record_gpu_agents(static_cast<std::unique_ptr<tool_data_t>*>(user_data)->get());
    // In an attach, tool_attach starts to collect, after it has read the settings.
    if (!is_attach())
        g_sdk_wrapper->start_context(get_post_hsa_ctx());
}

static void set_up_services(const sdk_setup_t& setup, void* user_data)
{
    g_sdk_wrapper->create_context(&get_post_hsa_ctx());
    g_sdk_wrapper->create_context(&get_pre_hsa_ctx());

    // In an attach, the SDK reports the loaded kernels before it calls
    // on_hsa_runtime_loaded. This context must already be running by then.
    g_sdk_wrapper->configure_callback_tracing_service(get_pre_hsa_ctx(),
                                                      ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT,
                                                      nullptr,
                                                      0,
                                                      tool_tracing_callback,
                                                      user_data);

    // Always on, so a run without counters still records its dispatches.
    rocprofiler_tracing_operation_t dispatch_complete = ROCPROFILER_KERNEL_DISPATCH_COMPLETE;
    g_sdk_wrapper->configure_callback_tracing_service(get_post_hsa_ctx(),
                                                      ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH,
                                                      &dispatch_complete,
                                                      1,
                                                      kernel_dispatch_callback,
                                                      user_data);

    // Declare counters before HSA loads so the SDK picks the legacy intercept path;
    // queue interposition (the default) cannot collect counters.
    auto* tool_data_ptr = static_cast<std::unique_ptr<tool_data_t>*>(user_data);
    if (setup.collect_counters)
    {
        g_sdk_wrapper->configure_callback_dispatch_counting_service(get_post_hsa_ctx(),
                                                                    dispatch_callback,
                                                                    user_data,
                                                                    record_callback,
                                                                    user_data);
    }

    if (setup.trace_markers)
    {
        // Ranges and marks; roctxGetThreadId opens no range.
        constexpr std::array<rocprofiler_tracing_operation_t, 3> marker_operations{
            ROCPROFILER_MARKER_CORE_RANGE_API_ID_roctxMarkA,
            ROCPROFILER_MARKER_CORE_RANGE_API_ID_roctxThreadRangeA,
            ROCPROFILER_MARKER_CORE_RANGE_API_ID_roctxProcessRangeA};
        // ROCTX ranges can open before HSA loads, around the first GPU call.
        g_sdk_wrapper->configure_callback_tracing_service(get_pre_hsa_ctx(),
                                                          ROCPROFILER_CALLBACK_TRACING_MARKER_CORE_RANGE_API,
                                                          marker_operations.data(),
                                                          marker_operations.size(),
                                                          marker_callback,
                                                          user_data);
    }

    if (tool_data_ptr->get()->pc_sampling->enabled())
    {
        const auto gpu_agents      = query_gpu_agents();
        size_t     configured_gpus = 0;
        try
        {
            configured_gpus = tool_data_ptr->get()->pc_sampling->configure(get_post_hsa_ctx(),
                                                                           gpu_agents,
                                                                           pc_sampling_callback,
                                                                           user_data);
        }
        catch (const std::exception& error)
        {
            std::cerr << "[rocprofiler-compute] " << error.what() << '\n';
        }
        catch (...)
        {
            std::cerr << "[rocprofiler-compute] Failed to set up PC sampling\n";
        }

        if (configured_gpus == 0)
        {
            std::cerr << "[rocprofiler-compute] ERROR: No GPU accepts PC sampling. See the "
                         "warnings above.\n";
            // Without samples, a launch stops here. In an attach, tool_attach returns
            // the error.
            if (!is_attach())
                std::exit(EXIT_FAILURE);
            tool_data_ptr->get()->setup_failed = true;
        }
    }

    g_sdk_wrapper->start_context(get_pre_hsa_ctx());
}

int tool_init(rocprofiler_client_finalize_t, void* user_data)
{
    assert(user_data);
    std::clog << "[rocprofiler-compute] In tool init\n";
    // The SDK ignores the return value of tool_init, so tool_attach returns the error.
    if (!run_setup([user_data] { set_up_services(g_sdk_setup, user_data); }))
        static_cast<std::unique_ptr<tool_data_t>*>(user_data)->get()->setup_failed = true;
    return 0;
}

void generate_output(tool_data_t* tool_data)
{
    g_output_registry.generate_all(*tool_data);
}

/// Deletes the data, the output file names and the variables of an attach. Keeps the
/// kernel names, because the SDK reports each kernel only once.
void clear_attach_data(tool_data_t& tool_data)
{
    std::lock_guard<std::mutex> lock(tool_data.mut);
    tool_data.counter_records.clear();
    tool_data.dispatch_records.clear();
    tool_data.marker_records.clear();

    // The writers skip a file without a name, so tool_fini writes nothing more.
    tool_data.output_filename.clear();
    tool_data.dispatch_filename.clear();
    tool_data.kernel_symbols_filename.clear();
    tool_data.agents_filename.clear();
    tool_data.markers_filename.clear();
    tool_data.pc_sampling->set_output_paths({}, {}, {});
    g_input_parameters->clear();
}

void tool_fini(void* user_data)
{
    g_tool_shutting_down.store(true, std::memory_order_release);
    assert(user_data);
    std::clog << "[rocprofiler-compute] In tool fini\n";
    rocprofiler_stop_context(get_post_hsa_ctx());
    rocprofiler_stop_context(get_pre_hsa_ctx());

    std::lock_guard<std::mutex> lock(g_output_mutex);
    auto* tool_data_ptr = static_cast<std::unique_ptr<tool_data_t>*>(user_data);
    generate_output(tool_data_ptr->get());

    tool_data_ptr->reset();
}

/// Applies the settings of an attach and starts its contexts. Returns whether it
/// succeeded.
static bool start_attach(tool_data_t&                    tool_data,
                         const rocprofiler_context_id_t* context_ids,
                         uint64_t                        context_ids_length)
{
    if (tool_data.setup_failed)
        return false;

    g_input_parameters->reload();
    if (read_sdk_setup(*g_input_parameters) != g_sdk_setup)
    {
        std::cerr << "[rocprofiler-compute] ERROR: A re-attach cannot change the PC sampling "
                     "settings, or switch between counters and PC sampling. Restart the "
                     "application to change them.\n";
        return false;
    }

    set_output_paths(tool_data);
    {
        // The application can load a kernel at the same time.
        std::lock_guard<std::mutex> lock(tool_data.mut);
        read_settings(&tool_data);
        tool_data.target_kernel_ids.clear();
        for (const auto& [kernel_id, symbol] : tool_data.kernel_symbols)
            add_target_kernel(tool_data, kernel_id);
    }
    // The counters can be new, and --kernel-iteration-range counts from 1 in each attach.
    g_sdk_callbacks->reset();

    return run_setup(
        [&]
        {
            for (uint64_t i = 0; i < context_ids_length; ++i)
            {
                if (!g_sdk_wrapper->is_context_active(context_ids[i]))
                    g_sdk_wrapper->start_context(context_ids[i]);
            }
        });
}

/// Starts to collect data for an attach. If this does not return 0, the SDK fails
/// the attach.
int tool_attach(rocprofiler_context_id_t* context_ids, uint64_t context_ids_length, void* user_data)
{
    try
    {
        assert(user_data);
        std::lock_guard<std::mutex> lock(g_output_mutex);
        auto* tool_data = static_cast<std::unique_ptr<tool_data_t>*>(user_data)->get();
        if (!tool_data)
            return -1;
        if (start_attach(*tool_data, context_ids, context_ids_length))
            return 0;
        clear_attach_data(*tool_data);
    }
    catch (const std::exception& error)
    {
        std::cerr << "[rocprofiler-compute] Failed to attach: " << error.what() << '\n';
    }
    catch (...)
    {
        std::cerr << "[rocprofiler-compute] Failed to attach\n";
    }
    return -1;
}

/// Writes the data of an attach. The SDK has already stopped the collection, so no
/// new data arrives.
void tool_detach(void* user_data)
{
    try
    {
        assert(user_data);
        std::lock_guard<std::mutex> lock(g_output_mutex);
        auto* tool_data = static_cast<std::unique_ptr<tool_data_t>*>(user_data)->get();
        if (!tool_data)
            return;

        generate_output(tool_data);
        clear_attach_data(*tool_data);
    }
    catch (...)
    {
        std::cerr << "[rocprofiler-compute] Failed to detach\n";
    }
}

}  // namespace rocprofiler_compute_tool

std::unique_ptr<tool_data_t> create_tool_data(rocprofiler_client_id_t* /*id*/)
{
    auto tool_data = std::make_unique<tool_data_t>();

    const auto pc_sampling_method = g_input_parameters->get_pc_sampling_method();
    if (!pc_sampling_method.empty())
    {
        pc_sampling_settings_t settings;
        settings.mode          = g_sdk_setup.pc_sampling_mode;
        settings.interval      = g_sdk_setup.pc_sampling_interval;
        tool_data->pc_sampling = std::make_shared<pc_sampling_feature_t>(std::move(settings),
                                                                         g_sdk_wrapper);
    }
    set_output_paths(*tool_data);
    read_settings(tool_data.get());
    return tool_data;
}

/// Reads the settings that a re-attach can change.
static void read_settings(tool_data_t* tool_data)
{
    // ROCPROF_COUNTERS env. var. is a string like "pmc: counter1 counter2 ..."
    tool_data->requested_counters = std::string{g_input_parameters->get_requested_counters()};

    tool_data->iteration_multiplexing = g_input_parameters->get_iteration_multiplexing() == "1";

    // ROCPROF_KERNEL_FILTER_INCLUDE_REGEX env. var. is a regex string like
    // kernel_name_1|kernel_name_2|... Used to collect counters only for kernels
    // with names matching the regex
    tool_data->kernel_filter_include_regex = std::string{
        g_input_parameters->get_kernel_filter_include_regex()};

    // ROCPROF_KERNEL_FILTER_RANGE env. var. is a string like "[4,7-9,...]"
    std::string v_str{g_input_parameters->get_kernel_filter_range()};
    // Remove square brackets at the ends if present
    if (!v_str.empty() && v_str.front() == '[')
        v_str.erase(0, 1);
    if (!v_str.empty() && v_str.back() == ']')
        v_str.pop_back();
    // Parse the range string into vector of pairs
    tool_data->kernel_filter_ranges.clear();
    std::istringstream ss{v_str};
    for (std::string token; std::getline(ss, token, ',');)
    {
        size_t dash_pos = token.find('-');
        try
        {
            if (dash_pos == std::string::npos)
            {
                // single number
                uint64_t num = std::stoull(token);
                tool_data->kernel_filter_ranges.emplace_back(num, num);
            }
            else
            {
                // range of numbers
                uint64_t start = std::stoull(token.substr(0, dash_pos));
                uint64_t end   = std::stoull(token.substr(dash_pos + 1));
                tool_data->kernel_filter_ranges.emplace_back(start, end);
            }
        }
        catch (const std::invalid_argument&)
        {
            std::cerr << "[rocprofiler-compute] [" << __FUNCTION__
                      << "] ERROR: Invalid entry in ROCPROF_KERNEL_FILTER_RANGE: " << token
                      << std::endl;
        }
    }
}

rocprofiler_tool_configure_result_t* rocprofiler_configure(uint32_t                 version,
                                                           const char*              runtime_version,
                                                           uint32_t                 priority,
                                                           rocprofiler_client_id_t* id)
{
    // set the client name
    id->name = "[rocprofiler-compute]";

    // compute major/minor/patch version info
    uint32_t major = version / 10000;
    uint32_t minor = (version % 10000) / 100;
    uint32_t patch = version % 100;

    // generate info string
    auto info = std::stringstream{};
    info << id->name << " [" << __FUNCTION__ << "] (priority=" << priority
         << ") is using rocprofiler-sdk v" << major << "." << minor << "." << patch << " ("
         << runtime_version << ")";

    std::clog << info.str() << std::endl;

    // create configure data
    if (!g_cfg)
    {
        const auto create_configure_data = [id]
        {
            g_sdk_setup         = read_sdk_setup(*g_input_parameters);
            g_tool_data         = create_tool_data(id);
            auto* tool_data_ptr = &g_tool_data;

            g_output_registry.register_writer(std::make_shared<CsvCountersWriter>());
            g_output_registry.register_writer(std::make_shared<DispatchWriter>());
            g_output_registry.register_writer(std::make_shared<KernelSymbolsWriter>());
            g_output_registry.register_writer(std::make_shared<AgentWriter>());
            g_output_registry.register_writer(std::make_shared<MarkerWriter>());
            g_output_registry.register_writer(g_tool_data->pc_sampling);

            g_cfg = std::make_shared<rocprofiler_tool_configure_result_t>(
                rocprofiler_tool_configure_result_t{sizeof(rocprofiler_tool_configure_result_t),
                                                    &tool_init,
                                                    &tool_fini,
                                                    static_cast<void*>(tool_data_ptr)});

            // Defer HSA-touching counter setup until HSA actually loads in the
            // process. See on_hsa_runtime_loaded for rationale.
            g_sdk_wrapper->at_intercept_table_registration_hsa(&rocprofiler_compute_tool::on_hsa_runtime_loaded,
                                                               static_cast<void*>(tool_data_ptr));
        };
        if (!run_setup(create_configure_data))
            return nullptr;
    }

    return g_cfg.get();
}

#if __has_include(<rocprofiler-sdk/experimental/registration.h>)
rocprofiler_tool_configure_attach_result_t* rocprofiler_configure_attach(uint32_t /*version*/,
                                                                         const char* /*runtime_version*/,
                                                                         uint32_t /*priority*/,
                                                                         rocprofiler_client_id_t* /*id*/)
{
    static auto result = rocprofiler_tool_configure_attach_result_t{
        sizeof(rocprofiler_tool_configure_attach_result_t),
        [](rocprofiler_client_detach_t,
           rocprofiler_context_id_t* context_ids,
           uint64_t                  context_ids_length,
           void*                     tool_data)
        { return rocprofiler_compute_tool::tool_attach(context_ids, context_ids_length, tool_data); },
        &rocprofiler_compute_tool::tool_detach,
        static_cast<void*>(&g_tool_data)};
    return &result;
}
#endif
