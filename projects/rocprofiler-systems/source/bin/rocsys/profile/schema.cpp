// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocsys/profile/schema.hpp"
#include "rocsys/verb/parse.hpp"

#include "parser/backend.hpp"
#include "parser/schema.hpp"

#include "common/env_vars.hpp"
#include "common/preset_registry.hpp"
#include "common/string_utility.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocprofsys::rocsys::profile
{
namespace
{
using parser::param_type;
using parser::schema_param;

constexpr std::string_view k_variable_prefix  = "ROCPROFSYS_";
constexpr auto             k_any_count        = std::numeric_limits<std::size_t>::max();
constexpr std::size_t      k_sample_timers    = 2;
constexpr double           k_minimum_cpu_rate = 1.0;
/// The tool the presets' usage lines name.
constexpr std::string_view k_tool_name          = "run";
constexpr std::string_view k_operations_backend = "rocprofiler-sdk-operations";

/// "--" and @p param_id with dashes, the spelling the tool generates for a setting.
std::string
spelling_of(std::string_view param_id)
{
    auto spelling = std::string{ param_id };
    std::ranges::replace(spelling, '_', '-');
    return "--" + spelling;
}

/// A switch that also takes true or false, so "--fork false" works.
schema_param
switch_row(schema_param param)
{
    param.type          = param_type::boolean;
    param.arg_max_count = 1;
    return param;
}

/// One or more tokens, joined with @p separator, or the list separator when unset.
schema_param
tokens_row(schema_param param, std::optional<std::string> separator = std::nullopt)
{
    param.arg_min_count = 1;
    param.arg_max_count = k_any_count;
    param.separator     = std::move(separator);
    return param;
}

/// An option with an implicit value, so it also works alone.
schema_param
bare_allowed(schema_param param, std::string implicit_value,
             std::optional<std::size_t> max_count)
{
    param.arg_min_count  = 0;
    param.arg_max_count  = max_count;
    param.implicit_value = std::move(implicit_value);
    return param;
}

// --- Hand-written rows, at the basic level, in help order.

std::vector<schema_param>
general_rows()
{
    return {
        tokens_row(schema_param{ .id          = "config",
                                 .description = "Configuration files, read in order",
                                 .category    = "general",
                                 .type        = param_type::path,
                                 .env         = env_vars::CONFIG_FILE,
                                 .arg         = "--config",
                                 .arg_aliases = { "-c" } },
                   ":"),
        bare_allowed(
            schema_param{ .id = "sample",
                          .description =
                              "Enable statistical sampling of call-stack; naming "
                              "a timer also chooses which timers run",
                          .category     = "general",
                          .type         = param_type::enumeration_list,
                          .choices      = { "cputime", "realtime" },
                          .arg          = "--sample",
                          .arg_aliases  = { "-S" },
                          .assigns      = { { "use_sampling", "true" } },
                          .choice_flags = { { "sampling_cputime", { "cputime" } },
                                            { "sampling_realtime", { "realtime" } } } },
            "", k_sample_timers),
        schema_param{ .id          = "rank_filter_id",
                      .description = "Name of the environment variable to read the MPI "
                                     "rank from for output filtering; use with "
                                     "--rank-filter-output or --rank-filter-logs",
                      .category    = "general",
                      .env         = env_vars::RANK_FILTER_ID,
                      .arg         = "--rank-filter-id" },
        schema_param{ .id = "rank_filter_output",
                      .description =
                          "Ranks for which file output is generated, such as "
                          "0,1,5-8. An empty value enables output for all ranks",
                      .category = "general",
                      .env      = env_vars::RANK_FILTER_OUTPUT,
                      .arg      = "--rank-filter-output" },
        schema_param{ .id          = "rank_filter_logs",
                      .description = "Ranks for which console output is generated, such "
                                     "as 0,1,5-8. An empty value enables output for all "
                                     "ranks",
                      .category    = "general",
                      .env         = env_vars::RANK_FILTER_LOGS,
                      .arg         = "--rank-filter-logs" },
    };
}

std::vector<schema_param>
output_rows()
{
    return {
        schema_param{ .id = "output_format",
                      .description =
                          "Output formats to produce; only the listed formats "
                          "are produced: pftrace (Perfetto trace; proto aliases "
                          "pftrace), rocpd (RocPD database), json and text "
                          "(profile; txt aliases text)",
                      .category = "output",
                      .type     = param_type::enumeration_list,
                      .choices  = { "pftrace", "proto", "rocpd", "json", "text", "txt" },
                      .arg      = "--output-format",
                      .assigns  = { { "cout_output", "false" } },
                      .choice_flags = { { "trace", { "pftrace", "proto" } },
                                        { "use_rocpd", { "rocpd" } },
                                        { "profile", { "json", "text", "txt" } },
                                        { "json_output", { "json" } },
                                        { "text_output", { "text", "txt" } } } },
        schema_param{ .id          = "output_prefix",
                      .description = "Prefix of the output file names",
                      .category    = "output",
                      .env         = env_vars::OUTPUT_PREFIX,
                      .arg         = "--output-prefix" },
    };
}

std::vector<schema_param>
tracing_rows()
{
    return {
        schema_param{ .id = "perfetto_file",
                      .description =
                          "Trace output file name; a relative path is relative "
                          "to the output path and prefix",
                      .category = "tracing",
                      .type     = param_type::path,
                      .env      = env_vars::PERFETTO_FILE,
                      .arg      = "--trace-file" },
        schema_param{ .id          = "perfetto_buffer_size_kb",
                      .description = "Size limit of the trace output, in KB",
                      .category    = "tracing",
                      .type        = param_type::integer,
                      .env         = env_vars::PERFETTO_BUFFER_SIZE_KB,
                      .arg         = "--trace-buffer-size" },
        schema_param{ .id = "perfetto_fill_policy",
                      .description =
                          "What happens to new data when the trace buffer is "
                          "full: discard ignores it, ring_buffer overwrites the "
                          "oldest data",
                      .category = "tracing",
                      .type     = param_type::enumeration,
                      .choices  = { "discard", "ring_buffer" },
                      .env      = env_vars::PERFETTO_FILL_POLICY,
                      .arg      = "--trace-fill-policy" },
        schema_param{ .id = "trace_delay",
                      .description =
                          "Seconds to wait before collecting trace and profile "
                          "data",
                      .category = "tracing",
                      .type     = param_type::number,
                      .env      = env_vars::TRACE_DELAY,
                      .arg      = "--trace-wait" },
        schema_param{ .id          = "trace_duration",
                      .description = "Seconds of trace and profile data collection",
                      .category    = "tracing",
                      .type        = param_type::number,
                      .env         = env_vars::TRACE_DURATION,
                      .arg         = "--trace-duration" },
        tokens_row(schema_param{ .id          = "trace_periods",
                                 .description = "Collection periods, each "
                                                "<DELAY>:<DURATION> or "
                                                "<DELAY>:<DURATION>:<REPEAT>",
                                 .category    = "tracing",
                                 .env         = env_vars::TRACE_PERIODS,
                                 .arg         = "--trace-periods" },
                   " "),
        schema_param{ .id          = "selected_regions",
                      .description = "Comma-separated roctx region names; when set, only "
                                     "activity inside a matching region is traced",
                      .category    = "tracing",
                      .env         = env_vars::SELECTED_REGIONS,
                      .arg         = "--selected-regions" },
        schema_param{ .id          = "trace_period_clock_id",
                      .description = "Clock of the trace wait, duration, and periods. "
                                     "cputime is the process CPU time, so it may need "
                                     "scaling by the number of active threads",
                      .category    = "tracing",
                      .type        = param_type::enumeration,
                      .choices     = { "realtime", "cputime" },
                      .env         = env_vars::TRACE_PERIOD_CLOCK_ID,
                      .arg         = "--trace-clock-id" },
    };
}

std::vector<schema_param>
process_rows()
{
    return {
        schema_param{ .id          = "process_sampling_freq",
                      .description = "Host and device samples per second",
                      .category    = "process",
                      .type        = param_type::number,
                      .env         = env_vars::PROCESS_SAMPLING_FREQ,
                      .arg         = "--process-freq" },
        schema_param{ .id          = "process_sampling_delay",
                      .description = "Seconds of real time to wait before the first host "
                                     "and device sample",
                      .category    = "process",
                      .type        = param_type::number,
                      .env         = env_vars::PROCESS_SAMPLING_DELAY,
                      .arg         = "--process-wait" },
        tokens_row(schema_param{
            .id          = "sampling_cpus",
            .description = "CPU IDs for frequency sampling, as numbers or ranges",
            .category    = "process",
            .env         = env_vars::SAMPLING_CPUS,
            .arg         = "--cpus" }),
        tokens_row(schema_param{ .id          = "sampling_gpus",
                                 .description = "GPU IDs for SMI queries, as numbers or "
                                                "ranges",
                                 .category    = "process",
                                 .env         = env_vars::SAMPLING_GPUS,
                                 .arg         = "--gpus" }),
        tokens_row(schema_param{ .id          = "sampling_ainics",
                                 .description = "AI NIC IDs for SMI queries",
                                 .category    = "process",
                                 .env         = env_vars::SAMPLING_AINICS,
                                 .arg         = "--ai-nics" }),
    };
}

std::vector<schema_param>
sampling_rows()
{
    return {
        schema_param{ .id          = "sampling_freq",
                      .description = "Samples per second",
                      .category    = "sampling",
                      .type        = param_type::number,
                      .env         = env_vars::SAMPLING_FREQ,
                      .arg         = "--sampling-freq",
                      .arg_aliases = { "-f", "--freq" },
                      .deprecated = parser::deprecation{ .replacement = "--sampling-freq",
                                                         .spellings   = { "--freq" } } },
        tokens_row(schema_param{ .id = "sampling_tids",
                                 .description =
                                     "Threads to sample, as numbers or ranges "
                                     "such as 2-4; 0 is the main thread, and "
                                     "each thread the application starts takes "
                                     "the next number",
                                 .category    = "sampling",
                                 .env         = env_vars::SAMPLING_TIDS,
                                 .arg         = "--tids",
                                 .arg_aliases = { "-t" } }),
        schema_param{ .id          = "sampling_delay",
                      .description = "Seconds to wait before the first sample, on the "
                                     "sampler's clock",
                      .category    = "sampling",
                      .type        = param_type::number,
                      .env         = env_vars::SAMPLING_DELAY,
                      .arg         = "--sampling-wait" },
        schema_param{ .id          = "sampling_duration",
                      .description = "Seconds of real time to sample",
                      .category    = "sampling",
                      .type        = param_type::number,
                      .env         = env_vars::SAMPLING_DURATION,
                      .arg         = "--sampling-duration" },
        switch_row(schema_param{ .id          = "sampling_cputime",
                                 .description = "Sample on a CPU-time timer; "
                                                "--sampling-cputime-freq, -delay, and "
                                                "-tids tune it",
                                 .category    = "sampling",
                                 .env         = env_vars::SAMPLING_CPUTIME,
                                 .arg         = "--sample-cputime" }),
        switch_row(schema_param{ .id          = "sampling_realtime",
                                 .description = "Sample on a real-time timer, which also "
                                                "samples idle threads; "
                                                "--sampling-realtime-freq, -delay, and "
                                                "-tids tune it",
                                 .category    = "sampling",
                                 .env         = env_vars::SAMPLING_REALTIME,
                                 .arg         = "--sample-realtime" }),
        switch_row(schema_param{ .id          = "sampling_overflow",
                                 .description = "Sample on the overflow of an event; "
                                                "--sampling-overflow-event, -freq, and "
                                                "-tids tune it",
                                 .category    = "sampling",
                                 .env         = env_vars::SAMPLING_OVERFLOW,
                                 .arg         = "--sample-overflow" }),
    };
}

std::vector<schema_param>
counter_rows()
{
    return {
        tokens_row(schema_param{ .id          = "papi_events",
                                 .description = "CPU hardware counter events to record "
                                                "(see rocprof-sys-avail -H -c CPU)",
                                 .category    = "counters",
                                 .env         = env_vars::PAPI_EVENTS,
                                 .arg         = "--cpu-events",
                                 .arg_aliases = { "-C" } }),
        tokens_row(schema_param{ .id          = "rocm_events",
                                 .description = "GPU hardware counter events to record "
                                                "(see rocprof-sys-avail -H -c GPU)",
                                 .category    = "counters",
                                 .env         = env_vars::ROCM_EVENTS,
                                 .arg         = "--gpu-events",
                                 .arg_aliases = { "-G" } }),
    };
}

std::vector<schema_param>
preset_rows()
{
    return {
        schema_param{ .id          = "preset",
                      .description = "Preset to apply, by name or as a path to a JSON "
                                     "file; options on the command line override it",
                      .category    = "preset",
                      .arg         = "--preset" },
        schema_param{ .id          = "list_presets",
                      .description = "List the presets and exit",
                      .category    = "preset",
                      .type        = param_type::boolean,
                      .arg         = "--list-presets" },
        schema_param{ .id          = "explain",
                      .description = "Describe a preset and exit",
                      .category    = "preset",
                      .arg         = "--explain" },
        bare_allowed(
            schema_param{ .id          = "gpu",
                          .description = "Collect GPU metrics through amd-smi; "
                                         "names choose the metrics",
                          .category    = "preset",
                          .type        = param_type::enumeration_list,
                          .choices = { "busy", "temp", "power", "mem_usage", "sdma_usage",
                                       "gfx_clock", "mem_clock", "jpeg_activity",
                                       "vcn_activity", "xgmi", "all", "none" },
                          .arg     = "--gpu",
                          .assigns = { { "use_amd_smi", "true" },
                                       { "use_process_sampling", "true" } },
                          .forwards = { "amd_smi_metrics" } },
            "", 1),
        bare_allowed(schema_param{ .id          = "cpu",
                                   .description = "Sample call-stacks on the CPU, 100 "
                                                  "times per second or at the rate given",
                                   .category    = "preset",
                                   .type        = param_type::integer,
                                   .min         = k_minimum_cpu_rate,
                                   .arg         = "--cpu",
                                   .assigns     = { { "use_sampling", "true" } },
                                   .forwards    = { "sampling_freq" } },
                     "100", 1),
        bare_allowed(schema_param{ .id = "export_config",
                                   .description =
                                       "Write the resolved configuration as "
                                       "JSON to this file, or to standard "
                                       "output when no file is given, and exit",
                                   .category = "preset",
                                   .arg      = "--export-config" },
                     "", 1),
    };
}

std::vector<schema_param>
other_rows()
{
    return {
        switch_row(schema_param{ .id = "sampling_include_inlines",
                                 .description =
                                     "Include inline information in the output "
                                     "when available",
                                 .category    = "misc",
                                 .env         = env_vars::SAMPLING_INCLUDE_INLINES,
                                 .arg         = "--inlines",
                                 .arg_aliases = { "-i" } }),
        switch_row(schema_param{ .id = "tool_fork",
                                 .description =
                                     "Start the application with fork and exec "
                                     "instead of replacing the process",
                                 .category = "execution",
                                 .env      = env_vars::k_tool_fork,
                                 .arg      = "--fork" }),
        schema_param{ .id          = "tool_launcher",
                      .description = "Name (or regular expression) of the target "
                                     "executable when the command starts with a launcher "
                                     "such as mpirun: rocsys inserts itself before that "
                                     "executable",
                      .category    = "parallelism",
                      .env         = env_vars::k_tool_launcher,
                      .arg         = "--launcher",
                      .arg_aliases = { "-l" } },
        switch_row(schema_param{ .id          = "monochrome",
                                 .description = "Disable colorized output",
                                 .category    = "debug",
                                 .env         = env_vars::MONOCHROME,
                                 .arg         = "--monochrome" }),
    };
}
// --- The output switches --output-format sets. They have no spelling (D13), so only
// --output-format, a preset, or the environment sets them.

schema_param
output_switch(std::string param_id, std::string env, std::string description)
{
    return schema_param{ .id          = std::move(param_id),
                         .description = std::move(description),
                         .category    = "output",
                         .level       = parser::param_level::advanced,
                         .type        = param_type::boolean,
                         .env         = std::move(env) };
}

std::vector<schema_param>
output_switch_rows()
{
    return {
        output_switch("trace", env_vars::TRACE, "Write the Perfetto trace"),
        output_switch("use_rocpd", env_vars::USE_ROCPD, "Write the RocPD database"),
        output_switch("profile", env_vars::PROFILE, "Write the call-stack profile"),
        output_switch("json_output", env_vars::JSON_OUTPUT, "Write the profile as JSON"),
        output_switch("text_output", env_vars::TEXT_OUTPUT, "Write the profile as text"),
        output_switch("cout_output", env_vars::COUT_OUTPUT,
                      "Print the profile to the console"),
    };
}

// --- Rows the tool generates from runtime settings, at the advanced level.

/// A runtime setting the tool turns into --<setting>.
struct generated_row
{
    std::string_view                  env;
    std::string_view                  category;
    parser::param_type                type = parser::param_type::string;
    std::span<const std::string_view> choices;
    /// The setting's description, as `rocprof-sys-avail -S -d` prints it.
    std::string_view description;
};

constexpr auto k_perfetto_backends =
    std::to_array<std::string_view>({ "all", "inprocess", "system" });

constexpr auto k_generated_rows = std::to_array<generated_row>({
    generated_row{ .env         = env_vars::CI,
                   .category    = "debug",
                   .type        = parser::param_type::boolean,
                   .description = "Enable some runtime validation checks (typically "
                                  "enabled for continuous integration)" },
    generated_row{ .env         = env_vars::LOG_FILE,
                   .category    = "debug",
                   .type        = parser::param_type::string,
                   .description = "Filename for the Rocprofiler-systems log file. Leave "
                                  "empty to not write to a file." },
    generated_row{ .env         = env_vars::DL_VERBOSE,
                   .category    = "debug",
                   .type        = parser::param_type::integer,
                   .description = "Verbosity within the rocprof-sys-dl library" },
    generated_row{ .env         = env_vars::KOKKOSP_KERNEL_LOGGER,
                   .category    = "debug",
                   .type        = parser::param_type::boolean,
                   .description = "Enables kernel logging" },
    generated_row{ .env         = env_vars::KOKKOSP_NAME_LENGTH_MAX,
                   .category    = "debug",
                   .type        = parser::param_type::integer,
                   .description = "Set this to a value > 0 to help avoid unnamed Kokkos "
                                  "Tools callbacks. Generally, unnamed callbacks are the "
                                  "demangled name of the function, which is very long" },
    generated_row{ .env         = env_vars::KOKKOSP_PREFIX,
                   .category    = "debug",
                   .type        = parser::param_type::string,
                   .description = "Set to [kokkos] to maintain old naming convention" },
    generated_row{ .env      = env_vars::PERFETTO_ANNOTATIONS,
                   .category = "debug",
                   .type     = parser::param_type::boolean,
                   .description =
                       "Include debug annotations in perfetto trace. When enabled, this "
                       "feature will encode information such as the values of the "
                       "function arguments (when available). Disabling this feature may "
                       "dramatically reduce the size of the trace" },
    generated_row{
        .env      = env_vars::SAMPLING_ALLOCATOR_SIZE,
        .category = "debug",
        .type     = parser::param_type::integer,
        .description =
            "The number of sampled threads handled by an allocator running in a "
            "background thread. Each thread that is sampled communicates with an "
            "allocator running in a background thread which handles storing/caching the "
            "data when it's buffer is full. Setting this value too high (i.e. equal to "
            "the number of threads when the thread count is high) may cause loss of data "
            "-- the sampler may fill a new buffer and overwrite old buffer data before "
            "the allocator can process it. Setting this value to 1 will result in a "
            "background allocator thread for every thread started by the application." },
    generated_row{ .env         = env_vars::USE_AMD_SMI,
                   .category    = "backend",
                   .type        = parser::param_type::boolean,
                   .description = "Enable sampling GPU power, temp, utilization, "
                                  "vcn_activity, jpeg_activity and memory usage" },
    generated_row{
        .env      = env_vars::USE_HIPFILE,
        .category = "backend",
        .type     = parser::param_type::boolean,
        .description =
            "Enable periodic sampling of hipFile's AMD Infinity Storage I/O statistics "
            "(bytes, bandwidth, op counts, errors). Requires the target application to "
            "use hipFile. Collection needs hipFile's statistics server "
            "(HIPFILE_STATS_LEVEL, default 1); 0 disables it and yields no telemetry." },
    generated_row{ .env         = env_vars::USE_KOKKOSP,
                   .category    = "backend",
                   .type        = parser::param_type::boolean,
                   .description = "Enable support for Kokkos Tools" },
    generated_row{
        .env      = env_vars::USE_PROCESS_SAMPLING,
        .category = "backend",
        .type     = parser::param_type::boolean,
        .description =
            "Enable a background thread which samples process-level and system metrics "
            "such as the CPU/GPU freq, power, memory usage, etc." },
    generated_row{ .env         = env_vars::USE_SAMPLING,
                   .category    = "backend",
                   .type        = parser::param_type::boolean,
                   .description = "Enable statistical sampling of call-stack" },
    generated_row{
        .env      = env_vars::HIPFILE_METRICS,
        .category = "backend",
        .type     = parser::param_type::string,
        .description =
            "hipFile metrics to collect: bytes, ops, fastpath, fallback, unaligned, "
            "errors, bandwidth. Each name selects both the read and the write track. An "
            "empty value implies 'all' and 'none' suppresses all." },
    generated_row{
        .env      = env_vars::AMD_SMI_METRICS,
        .category = "backend",
        .type     = parser::param_type::string,
        .description =
            "amd-smi metrics to collect: busy, temp, power, mem_usage, sdma_usage, "
            "gfx_clock, mem_clock, jpeg_activity, vcn_activity, xgmi, sdma_usage. An "
            "empty value implies 'all' and 'none' suppresses all." },
    generated_row{ .env         = env_vars::TRACE_THREAD_BARRIERS,
                   .category    = "backend",
                   .type        = parser::param_type::boolean,
                   .description = "Enable tracing calls to pthread_barrier functions." },
    generated_row{ .env         = env_vars::TRACE_THREAD_JOIN,
                   .category    = "backend",
                   .type        = parser::param_type::boolean,
                   .description = "Enable tracing calls to pthread_join functions." },
    generated_row{ .env         = env_vars::TRACE_THREAD_LOCKS,
                   .category    = "backend",
                   .type        = parser::param_type::boolean,
                   .description = "Enable tracing calls to pthread_mutex_lock, "
                                  "pthread_mutex_unlock, pthread_mutex_trylock" },
    generated_row{ .env         = env_vars::TRACE_THREAD_RW_LOCKS,
                   .category    = "backend",
                   .type        = parser::param_type::boolean,
                   .description = "Enable tracing calls to pthread_rwlock_* functions. "
                                  "May cause deadlocks with ROCm-enabled OpenMPI." },
    generated_row{ .env         = env_vars::TRACE_THREAD_SPIN_LOCKS,
                   .category    = "backend",
                   .type        = parser::param_type::boolean,
                   .description = "Enable tracing calls to pthread_spin_* functions. May "
                                  "cause deadlocks with MPI distributions." },
    generated_row{ .env      = env_vars::UNIFIED_MEMORY_OUTPUT_PATH,
                   .category = "backend",
                   .type     = parser::param_type::string,
                   .description =
                       "Explicitly specify the output folder for unified memory "
                       "profiling reports. When empty, unified memory reports are "
                       "written next to the active trace backend output." },
    generated_row{ .env      = env_vars::USE_UNIFIED_MEMORY_PROFILING,
                   .category = "backend",
                   .type     = parser::param_type::boolean,
                   .description =
                       "Enable unified memory profiling reports from KFD page fault and "
                       "migration events (requires HSA_XNACK=1 on a supported GPU; "
                       "required KFD tracing is enabled automatically)" },
    generated_row{
        .env      = env_vars::NUM_THREADS_HINT,
        .category = "parallelism",
        .type     = parser::param_type::integer,
        .description =
            "This is hint for how many threads are expected to be created in the "
            "application. Setting this value allows rocprof-sys to preallocate resources "
            "during initialization and warn about any potential issues. For example, "
            "when call-stack sampling, each thread has a unique sampler instance which "
            "communicates with an allocator instance running in a background thread. "
            "Each allocator only handles N sampling instances (where N is the value of "
            "ROCPROFSYS_SAMPLING_ALLOCATOR_SIZE). When this hint is set to >= the number "
            "of threads that get sampled, rocprof-sys can start all the background "
            "threads during initialization" },
    generated_row{ .env      = env_vars::THREAD_POOL_SIZE,
                   .category = "parallelism",
                   .type     = parser::param_type::integer,
                   .description =
                       "Max number of threads for processing background tasks" },
    generated_row{
        .env      = env_vars::SAMPLING_CPUTIME_DELAY,
        .category = "sampling",
        .type     = parser::param_type::number,
        .description =
            "Time (in seconds) to wait before the first CPU-time sampling signal is "
            "delivered. Defaults to ROCPROFSYS_SAMPLING_DELAY when <= 0.0" },
    generated_row{ .env         = env_vars::SAMPLING_CPUTIME_FREQ,
                   .category    = "sampling",
                   .type        = parser::param_type::number,
                   .description = "Number of software interrupts per second of CPU-time. "
                                  "Defaults to ROCPROFSYS_SAMPLING_FREQ when <= 0.0" },
    generated_row{ .env         = env_vars::SAMPLING_CPUTIME_SIGNAL,
                   .category    = "sampling",
                   .type        = parser::param_type::integer,
                   .description = "Modify this value only if the target process is also "
                                  "using the same signal (SIGPROF)" },
    generated_row{ .env      = env_vars::SAMPLING_CPUTIME_TIDS,
                   .category = "sampling",
                   .type     = parser::param_type::string,
                   .description =
                       "Same as ROCPROFSYS_SAMPLING_TIDS but applies specifically to "
                       "samplers whose timers are based on the CPU-time. This is useful "
                       "when you want to restrict samples to particular threads." },
    generated_row{
        .env      = env_vars::SAMPLING_KEEP_INTERNAL,
        .category = "sampling",
        .type     = parser::param_type::boolean,
        .description =
            "Configure whether the statistical samples should include call-stack entries "
            "from internal routines in rocprof-sys. E.g. when ON, the call-stack will "
            "show functions like rocprofsys_push_trace. If disabled, rocprof-sys will "
            "attempt to filter out internal routines from the sampling call-stacks" },
    generated_row{ .env      = env_vars::SAMPLING_OVERFLOW_EVENT,
                   .category = "sampling",
                   .type     = parser::param_type::string,
                   .description =
                       "Metric for overflow sampling. Defaults to "
                       "perf::PERF_COUNT_HW_CACHE_REFERENCES. For full list of events "
                       "see: rocprof-sys-avail -H -c CPU -r overflow" },
    generated_row{ .env         = env_vars::SAMPLING_OVERFLOW_FREQ,
                   .category    = "sampling",
                   .type        = parser::param_type::number,
                   .description = "Number of events in between each sample. Defaults to "
                                  "ROCPROFSYS_SAMPLING_FREQ when <= 0.0" },
    generated_row{ .env         = env_vars::SAMPLING_OVERFLOW_SIGNAL,
                   .category    = "sampling",
                   .type        = parser::param_type::integer,
                   .description = "Modify this value only if the target process is also "
                                  "using the same signal (SIGRTMIN + 1)" },
    generated_row{
        .env      = env_vars::SAMPLING_OVERFLOW_TIDS,
        .category = "sampling",
        .type     = parser::param_type::string,
        .description =
            "Same as ROCPROFSYS_SAMPLING_TIDS but applies specifically to samplers whose "
            "samples are based on the overflow of a particular event. This is useful "
            "when you want to restrict samples to particular threads." },
    generated_row{
        .env      = env_vars::SAMPLING_REALTIME_DELAY,
        .category = "sampling",
        .type     = parser::param_type::number,
        .description =
            "Time (in seconds) to wait before the first real (wall) time sampling signal "
            "is delivered. Defaults to ROCPROFSYS_SAMPLING_DELAY when <= 0.0" },
    generated_row{ .env      = env_vars::SAMPLING_REALTIME_FREQ,
                   .category = "sampling",
                   .type     = parser::param_type::number,
                   .description =
                       "Number of software interrupts per second of real (wall) time. "
                       "Defaults to ROCPROFSYS_SAMPLING_FREQ when <= 0.0" },
    generated_row{ .env         = env_vars::SAMPLING_REALTIME_SIGNAL,
                   .category    = "sampling",
                   .type        = parser::param_type::integer,
                   .description = "Modify this value only if the target process is also "
                                  "using the same signal (SIGRTMIN)" },
    generated_row{
        .env      = env_vars::SAMPLING_REALTIME_TIDS,
        .category = "sampling",
        .type     = parser::param_type::string,
        .description =
            "Same as ROCPROFSYS_SAMPLING_TIDS but applies specifically to samplers whose "
            "timers are based on the real (wall) time. This is useful when you want to "
            "restrict samples to particular threads." },
    generated_row{ .env         = env_vars::ENABLE_CATEGORIES,
                   .category    = "category",
                   .type        = parser::param_type::string,
                   .description = "Enable collecting profiling and trace data for these "
                                  "categories and disable all other categories" },
    generated_row{
        .env      = env_vars::DISABLE_CATEGORIES,
        .category = "category",
        .type     = parser::param_type::string,
        .description =
            "Disable collecting profiling and trace data for these categories" },
    generated_row{ .env         = env_vars::TMPDIR,
                   .category    = "io",
                   .type        = parser::param_type::string,
                   .description = "Base directory for temporary files" },
    generated_row{
        .env      = env_vars::USE_PID,
        .category = "io",
        .type     = parser::param_type::boolean,
        .description =
            "Enable tagging filenames with process identifier (either MPI rank or pid)" },
    generated_row{
        .env      = env_vars::TIME_OUTPUT,
        .category = "io",
        .type     = parser::param_type::boolean,
        .description =
            "Output data to subfolder w/ a timestamp (see also: TIME_FORMAT)" },
    generated_row{ .env      = env_vars::USE_TEMPORARY_FILES,
                   .category = "io",
                   .type     = parser::param_type::boolean,
                   .description =
                       "Write data to temporary files to minimize the memory usage of "
                       "rocprof-sys, e.g. call-stack samples will be periodically "
                       "written to a file and re-loaded during finalization" },
    generated_row{ .env         = env_vars::PERFETTO_BACKEND,
                   .category    = "perfetto",
                   .type        = parser::param_type::enumeration,
                   .choices     = k_perfetto_backends,
                   .description = "Specify the perfetto backend to activate. Options "
                                  "are: 'inprocess', 'system', or 'all'" },
    generated_row{
        .env      = env_vars::ROCM_GROUP_BY_QUEUE,
        .category = "perfetto",
        .type     = parser::param_type::boolean,
        .description =
            "By default, Perfetto trace will show the HIP streams to which kernel and "
            "memory copy operations submitted. With the `ROCPROFSYS_ROCM_GROUP_BY_QUEUE` "
            "option, the trace will display HSA queues to which these kernel and memory "
            "operations were submitted." },
    generated_row{ .env         = env_vars::PERFETTO_FLUSH_PERIOD,
                   .category    = "perfetto",
                   .type        = parser::param_type::integer,
                   .description = "Set Perfetto flush period (in ms)" },
    generated_row{ .env      = env_vars::PERFETTO_SHMEM_SIZE_HINT_KB,
                   .category = "perfetto",
                   .type     = parser::param_type::integer,
                   .description =
                       "Hint for shared-memory buffer size in perfetto (in KB)" },
    generated_row{
        .env      = env_vars::TIMEMORY_COMPONENTS,
        .category = "profiling",
        .type     = parser::param_type::string,
        .description =
            "List of components to collect via timemory (see `rocprof-sys-avail -C`)" },
    generated_row{ .env      = env_vars::GPU_PERF_COUNTERS,
                   .category = "rocm",
                   .type     = parser::param_type::string,
                   .description =
                       "GPU hardware counters to collect via device counting service "
                       "(PMC polled sampling). Comma-separated list of counter names "
                       "(e.g. SQ_WAVES,SQ_BUSY_CYCLES). Independent from "
                       "ROCPROFSYS_ROCM_EVENTS which controls kernel dispatch counters. "
                       "If empty, no PMC sampling is performed." },
    generated_row{ .env         = env_vars::USE_AINIC,
                   .category    = "misc",
                   .type        = parser::param_type::boolean,
                   .description = "Enable tracking for AI NIC metrics" },
    generated_row{ .env         = env_vars::KILL_DELAY,
                   .category    = "misc",
                   .type        = parser::param_type::integer,
                   .description = "Delay (in seconds) before terminating the process "
                                  "after a kill signal is received." },
    generated_row{ .env      = env_vars::CPU_METRICS,
                   .category = "misc",
                   .type     = parser::param_type::string,
                   .description =
                       "CPU metrics to collect. Comma-separated tokens: frequency, load, "
                       "memory (page_rss+virt_mem+peak_rss), ctx_switches, page_faults, "
                       "cpu_time (user_time+kernel_time). Fine-grained: page_rss, "
                       "virt_mem, peak_rss, user_time, kernel_time. Special: all, none" },
    generated_row{
        .env      = env_vars::KOKKOSP_DEEP_COPY,
        .category = "misc",
        .type     = parser::param_type::boolean,
        .description =
            "Enable tracking deep copies (warning: may corrupt flamegraph in perfetto)" },
});

schema_param
make_row(const generated_row& row)
{
    auto param     = schema_param{};
    param.env      = std::string{ row.env };
    param.id       = utility::string::to_lower(row.env.substr(k_variable_prefix.size()));
    param.arg      = spelling_of(param.id);
    param.category = std::string{ row.category };
    param.level    = parser::param_level::advanced;
    param.type     = row.type;
    param.description = std::string{ row.description };
    param.choices     = { row.choices.begin(), row.choices.end() };
    if(row.type == parser::param_type::boolean)
    {
        param.arg_max_count = 1;
    }
    else if(row.type == parser::param_type::string)
    {
        // The runtime reads the tokens as typed, joined with a space.
        param.arg_min_count = 1;
        param.arg_max_count = k_any_count;
        param.separator     = " ";
    }
    return param;
}
std::vector<schema_param>
generated_rows()
{
    auto rows = std::vector<schema_param>{};
    rows.reserve(k_generated_rows.size());
    std::ranges::transform(k_generated_rows, std::back_inserter(rows), make_row);
    return rows;
}

// --- ROCm operation filters: three rows for each domain the SDK lists operations for.

/// One of the three filters each domain has.
struct operation_filter
{
    /// Appended to "rocm_<domain>_operations" for the row's id.
    std::string_view id_suffix;
    /// What the row does with the names, after "Operations of the <domain> domain".
    std::string_view description;
};

constexpr auto k_filters = std::to_array<operation_filter>({
    { .id_suffix = "", .description = "to trace; the others in it are not traced" },
    { .id_suffix   = "_exclude",
      .description = "to leave out, after the names the inclusive filter keeps" },
    { .id_suffix = "_annotate_backtrace", .description = "that record a backtrace" },
});

std::string
operation_row_id(std::string_view domain, const operation_filter& filter)
{
    return fmt::format("rocm_{}_operations{}", domain, filter.id_suffix);
}

std::vector<schema_param>
operation_rows(const operations_t& operations)
{
    auto rows = std::vector<schema_param>{};
    for(const auto& domain : operations | std::views::keys)
    {
        for(const auto& filter : k_filters)
        {
            const auto param_id = operation_row_id(domain, filter);
            rows.push_back(
                schema_param{ .id          = param_id,
                              .description = fmt::format("Operations of the {} domain {}",
                                                         domain, filter.description),
                              .category    = "rocm",
                              .level       = parser::param_level::advanced,
                              .type        = param_type::enumeration_list,
                              .env = "ROCPROFSYS_" + utility::string::to_upper(param_id),
                              .arg = spelling_of(param_id),
                              .backend = std::string{ k_operations_backend } });
        }
    }
    return rows;
}

/// Lists, for each operation row, the operation names of its domain.
class operations_backend final : public parser::backend_interface
{
public:
    explicit operations_backend(const operations_t& operations)
    {
        for(const auto& [domain, names] : operations)
        {
            for(const auto& filter : k_filters)
            {
                m_names.emplace(operation_row_id(domain, filter), names);
            }
        }
    }

    [[nodiscard]] std::string_view name() const override { return k_operations_backend; }

    [[nodiscard]] std::vector<std::string> choices(
        const parser::schema_param& param) const override
    {
        const auto found = m_names.find(param.id);
        return found == m_names.end() ? std::vector<std::string>{} : found->second;
    }

private:
    /// Row id to the operation names of its domain.
    std::map<std::string, std::vector<std::string>, std::less<>> m_names;
};

// --- Help.

std::vector<verb::help_topic>
topics()
{
    return {
        { .name  = "general",
          .blurb = "Configuration file, sampling switch, rank filters" },
        { .name = "output", .blurb = "Output formats (pftrace/proto/rocpd/json/text)" },
        { .name  = "tracing",
          .blurb = "Trace file, buffer, delay, duration, and periods" },
        { .name = "process", .blurb = "Host/device process sampling options" },
        { .name = "sampling", .blurb = "Sampling frequency and timer options" },
        { .name = "counters", .blurb = "Hardware counter options (CPU/GPU events)" },
        { .name  = "preset",
          .blurb = "Preset, GPU and CPU shortcuts, and export options" },
        { .name = "rocm", .blurb = "ROCm operation filters and GPU counters" },
        { .name = "perfetto", .blurb = "Perfetto backend options" },
        { .name = "profiling", .blurb = "Profile components (timemory)" },
        { .name = "backend", .blurb = "Backend options (Kokkos, thread locks, hipFile)" },
        { .name = "category", .blurb = "Categories to enable or disable" },
        { .name = "parallelism", .blurb = "Launcher and thread pool options" },
        { .name = "io", .blurb = "Output file options" },
        { .name = "execution", .blurb = "Execution control options (e.g., --fork)" },
        { .name = "debug", .blurb = "Debug, logging, and color options" },
        { .name = "misc", .blurb = "Miscellaneous options" },
        { .name       = "gpu",
          .blurb      = "GPU metrics, device sampling, GPU counters",
          .option_ids = { "gpu", "use_amd_smi", "amd_smi_metrics", "sampling_gpus",
                          "use_process_sampling", "process_sampling_freq",
                          "process_sampling_delay", "rocm_events", "use_ainic",
                          "sampling_ainics" } },
        { .name       = "cpu",
          .blurb      = "CPU sampling, timers, CPU counters",
          .option_ids = { "cpu", "sample", "use_sampling", "sampling_freq",
                          "sampling_delay", "sampling_duration", "sampling_tids",
                          "sampling_cputime", "sampling_realtime", "sampling_overflow",
                          "sampling_cpus", "cpu_metrics", "papi_events" } },
        { .name       = "parallel",
          .blurb      = "Launcher, Kokkos, and per-rank options",
          .option_ids = { "tool_launcher", "use_kokkosp", "kokkosp_kernel_logger",
                          "kokkosp_prefix", "rank_filter_id", "rank_filter_output",
                          "rank_filter_logs" } },
    };
}

std::vector<std::string>
quick_start()
{
    return {
        "rocsys profile -- ./app                             Profile with the defaults",
        "rocsys profile --preset balanced -- ./app           Use a preset (see "
        "--list-presets)",
        "rocsys profile --output-format rocpd json -- ./app  Choose the outputs",
        "rocsys profile --cpu --gpu -- ./app                 Sample the CPUs and GPUs",
    };
}

void
add_rows(parser::schema& rows, std::vector<parser::schema_param> group)
{
    for(auto& param : group)
    {
        const auto param_id = param.id;
        if(!rows.add_param(std::move(param)))
        {
            throw std::logic_error(
                fmt::format("profile row '{}' clashes with another", param_id));
        }
    }
}

parser::schema
make_schema(const operations_t& operations)
{
    auto rows   = parser::schema{};
    auto groups = std::array{ general_rows(),
                              output_rows(),
                              tracing_rows(),
                              process_rows(),
                              sampling_rows(),
                              counter_rows(),
                              preset_rows(),
                              other_rows(),
                              output_switch_rows(),
                              generated_rows(),
                              operation_rows(operations) };
    for(auto& group : groups)
    {
        add_rows(rows, std::move(group));
    }
    return rows;
}
}  // namespace

verb::catalog
make_catalog(operations_t operations, std::shared_ptr<preset_registry> presets)
{
    auto schema = make_schema(operations);
    return { .schema       = std::move(schema),
             .make_backend = [operations = std::move(operations)]()
                 -> std::unique_ptr<parser::backend_interface> {
                 return std::make_unique<operations_backend>(operations);
             },
             .presets     = std::move(presets),
             .tool_name   = std::string{ k_tool_name },
             .topics      = topics(),
             .quick_start = quick_start() };
}
}  // namespace rocprofsys::rocsys::profile
