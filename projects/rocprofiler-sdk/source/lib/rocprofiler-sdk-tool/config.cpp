// MIT License
//
// Copyright (c) 2023-2025 Advanced Micro Devices, Inc.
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
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//

#include "config.hpp"
#include "kernel_filter_range.hpp"

#include "lib/common/defines.hpp"
#include "lib/common/demangle.hpp"
#include "lib/common/environment.hpp"
#include "lib/common/filesystem.hpp"
#include "lib/common/logging.hpp"
#include "lib/common/units.hpp"
#include "lib/common/utility.hpp"
#include "lib/output/output_key.hpp"

#include <rocprofiler-sdk/cxx/details/tokenize.hpp>

#include <fmt/format.h>

#include <linux/limits.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <ctime>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace rocprofiler
{
namespace tool
{
namespace
{
inline bool
not_is_space(int ch)
{
    return std::isspace(ch) == 0;
}

inline std::string
ltrim(std::string s, bool (*f)(int) = not_is_space)
{
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), f));
    return s;
}

inline std::string
rtrim(std::string s, bool (*f)(int) = not_is_space)
{
    s.erase(std::find_if(s.rbegin(), s.rend(), f).base(), s.end());
    return s;
}

inline std::string
trim(std::string s, bool (*f)(int) = not_is_space)
{
    ltrim(s, f);
    rtrim(s, f);
    return s;
}

// replace unsupported special chars with space
void
handle_special_chars(std::string& str)
{
    // Iterate over the string and replace any special characters with a space.
    auto pos = std::string::npos;
    while((pos = str.find_first_of("!@#$%&(),*+-./;<>?@{}^`~|")) != std::string::npos)
        str.at(pos) = ' ';
}

bool
has_counter_format(std::string const& str)
{
    return std::find_if(str.begin(), str.end(), [](unsigned char ch) {
               return (isalnum(ch) != 0 || ch == '_');
           }) != str.end();
}

std::vector<att_perfcounter>
parse_att_counters(std::string line)
{
    auto counters = std::vector<att_perfcounter>{};

    if(line.empty()) return counters;

    // strip the comment
    if(auto pos = line.find('#'); pos != std::string::npos) line = line.substr(0, pos);

    // trim line for any white spaces after comment strip
    trim(line);

    // check to see if comment stripping + trim resulted in empty line
    if(line.empty()) return counters;

    handle_special_chars(line);

    auto extract_counter_name_and_simd_mask = [](std::string& input) {
        auto ret = att_perfcounter{};

        size_t pos = input.find(':');

        if(pos != std::string::npos)
        {
            ret.counter_name = input.substr(0, pos);
            ret.simd_mask    = std::stoi(input.substr(pos + 1), nullptr, 16);
        }
        else
        {
            ret.counter_name = input;
        }
        return ret;
    };

    // regex to check if string is of the form "counter_name:simd_mask"
    std::set<std::string> unique_counters;

    auto input_ss = std::stringstream{line};
    while(true)
    {
        auto counter = std::string{};
        input_ss >> counter;
        if(counter.empty()) break;

        // Consider only those counters where combination of counter name and simd mask is unique
        if(unique_counters.insert(counter).second == false) continue;

        auto res = extract_counter_name_and_simd_mask(counter);
        counters.emplace_back(res);
    }

    return counters;
}

std::set<std::string>
parse_counters(std::string line, const std::string& qualifier)
{
    auto counters = std::set<std::string>{};

    if(line.empty()) return counters;

    // strip the comment
    if(auto pos = std::string::npos; (pos = line.find('#')) != std::string::npos)
        line = line.substr(0, pos);

    // trim line for any white spaces after comment strip
    trim(line);

    // check to see if comment stripping + trim resulted in empty line
    if(line.empty()) return counters;

    auto pos = std::string::npos;

    // should we handle an "pmc:" not being present? Seems like it should be a fatal error
    if((pos = line.find(qualifier)) != std::string::npos)
    {
        // strip out pmc qualifier
        line = line.substr(pos + qualifier.length());

        handle_special_chars(line);

        auto input_ss = std::stringstream{line};
        while(true)
        {
            auto counter = std::string{};
            input_ss >> counter;
            if(counter.empty())
                break;
            else if(counter != qualifier && has_counter_format(counter))
                counters.emplace(counter);
        }
    }

    return counters;
}

std::vector<std::set<std::string>>
parse_counter_envs()
{
    if(auto single_counter = get_env("ROCPROF_COUNTERS", std::string{}); !single_counter.empty())
    {
        return {parse_counters(single_counter, "pmc:")};
    }

    if(auto group_counters = get_env("ROCPROF_COUNTER_GROUPS", std::string{});
       !group_counters.empty())
    {
        auto counters = std::vector<std::set<std::string>>{};
        for(const auto& group : rocprofiler::sdk::parse::tokenize(group_counters, "\n"))
        {
            counters.emplace_back(parse_counters(group, "pmc:"));
        }
        return counters;
    }
    return {};
}
}  // namespace

config::config()
: base_type{base_type::load_from_env()}
, kernel_filter_range{get_kernel_filter_range(
      get_env("ROCPROF_KERNEL_FILTER_RANGE", std::string{}))}
, counters{parse_counter_envs()}
, spm_counters({parse_counters(get_env("ROCPROF_SPM_COUNTERS", std::string()), "spm:")})
, att_param_perfcounters{
      parse_att_counters(get_env("ROCPROF_ATT_PARAM_PERFCOUNTERS", std::string{}))}
{
    // SECURITY: ROCPROF_ATT_LIBRARY_PATH selects the directory from which the
    // advanced-thread-trace decoder library (librocprof-trace-decoder.so) is
    // dlopen'd. Do not honor this user-controllable environment variable in a
    // secure-execution context (setuid/setgid binaries, file capabilities, etc.),
    // otherwise an unprivileged local user could inject an arbitrary shared
    // library into a privileged process. Fall back to the default library search.
    if(common::is_at_secure() && !att_library_path.empty())
    {
        ROCP_WARNING << "[ROCPROF_ATT_LIBRARY_PATH] ignoring environment variable because the "
                        "process is running in a secure-execution context (AT_SECURE)";
        att_library_path.clear();
    }

    if(kernel_filter_include.empty()) kernel_filter_include = std::string{".*"};

    const std::unordered_map<std::string_view, rocprofiler_thread_trace_resource_mode_t>
        att_resource_modes = {
            {"default", ROCPROFILER_THREAD_TRACE_PARAMETER_RESOURCE_MODE_DEFAULT},
            {"hsa", ROCPROFILER_THREAD_TRACE_PARAMETER_RESOURCE_MODE_HSA},
            {"code-object", ROCPROFILER_THREAD_TRACE_PARAMETER_RESOURCE_MODE_CODE_OBJECT}};
    auto resource_mode = att_resource_modes.find(att_resource_mode);
    ROCP_FATAL_IF(resource_mode == att_resource_modes.end())
        << "Invalid value for ROCPROF_ATT_PARAM_RESOURCE_MODE: " << att_resource_mode
        << ". Valid choices are: default, hsa, code-object";
    att_resource_mode_value = resource_mode->second;

    std::unordered_map<std::string_view, rocprofiler_pc_sampling_unit_t> pc_sampling_unit_map = {
        {"none", ROCPROFILER_PC_SAMPLING_UNIT_NONE},
        {"instructions", ROCPROFILER_PC_SAMPLING_UNIT_INSTRUCTIONS},
        {"cycles", ROCPROFILER_PC_SAMPLING_UNIT_CYCLES},
        {"time", ROCPROFILER_PC_SAMPLING_UNIT_TIME}};

    std::unordered_map<std::string_view, rocprofiler_pc_sampling_method_t> pc_sampling_method_map =
        {{"none", ROCPROFILER_PC_SAMPLING_METHOD_NONE},
         {"stochastic", ROCPROFILER_PC_SAMPLING_METHOD_STOCHASTIC},
         {"host_trap", ROCPROFILER_PC_SAMPLING_METHOD_HOST_TRAP}};

    std::unordered_map<std::string_view, rocprofiler_spm_parameter_type_t> spm_type_map = {
        {"none", ROCPROFILER_SPM_PARAMETER_TYPE_NONE},
        {"sclk_cycles", ROCPROFILER_SPM_PARAMETER_TYPE_SAMPLE_INTERVAL_SCLK_CYCLES},
        {"refclk_cycles", ROCPROFILER_SPM_PARAMETER_TYPE_SAMPLE_INTERVAL_REFCLK_CYCLES}};

    try
    {
        pc_sampling_method_value = pc_sampling_method_map.at(pc_sampling_method);
    } catch(...)
    {
        ROCP_FATAL << "Invalid value for ROCPROF_PC_SAMPLING_METHOD: " << pc_sampling_method << "."
                   << "Valid choices are stochastic and host_trap\n";
    }

    if(pc_sampling_method_value == ROCPROFILER_PC_SAMPLING_METHOD_HOST_TRAP)
        pc_sampling_host_trap = true;
    else if(pc_sampling_method_value == ROCPROFILER_PC_SAMPLING_METHOD_STOCHASTIC)
        pc_sampling_stochastic = true;

    try
    {
        pc_sampling_unit_value = pc_sampling_unit_map.at(pc_sampling_unit);
    } catch(...)
    {
        ROCP_FATAL << "Invalid value for ROCPROF_PC_SAMPLING_UNIT: " << pc_sampling_unit << "."
                   << "Valid choices are instructions, cycles and time\n";
    }

    if(auto _collection_period = get_env("ROCPROF_COLLECTION_PERIOD", "");
       !_collection_period.empty())
    {
        for(const auto& _config : sdk::parse::tokenize(_collection_period, ";"))
        {
            auto _config_params = sdk::parse::tokenize(_config, ":");
            collection_periods.emplace(CollectionPeriod{std::stoull(_config_params.at(0)),
                                                        std::stoull(_config_params.at(1)),
                                                        std::stoull(_config_params.at(2))});
        }
    }

    try
    {
        spm_sample_interval_unit_value = spm_type_map.at(spm_sample_interval_unit);
    } catch(...)
    {
        ROCP_FATAL << "Invalid value for ROCPROF_SPM_SAMPLE_INTERVAL_UNIT: "
                   << spm_sample_interval_unit << ". "
                   << "Valid choices are: sclk_cycles, refclk_cycles\n";
    }

    if(lite_trace)
    {
        ROCP_FATAL_IF(!kernel_trace || !kernel_trace_fast_path)
            << "ROCPROF_LITE_TRACE requires kernel tracing through the fast path";

        const auto incompatible = std::vector<std::pair<std::string_view, bool>>{
            {"ROCPROF_HSA_CORE_API_TRACE", hsa_core_api_trace},
            {"ROCPROF_HSA_AMD_EXT_API_TRACE", hsa_amd_ext_api_trace},
            {"ROCPROF_HSA_IMAGE_EXT_API_TRACE", hsa_image_ext_api_trace},
            {"ROCPROF_HSA_FINALIZER_EXT_API_TRACE", hsa_finalizer_ext_api_trace},
            {"ROCPROF_MARKER_API_TRACE", marker_api_trace},
            {"ROCPROF_MEMORY_COPY_TRACE", memory_copy_trace},
            {"ROCPROF_MEMORY_ALLOCATION_TRACE", memory_allocation_trace},
            {"ROCPROF_SCRATCH_MEMORY_TRACE", scratch_memory_trace},
            {"ROCPROF_COUNTER_COLLECTION", counter_collection},
            {"ROCPROF_HIP_RUNTIME_API_TRACE", hip_runtime_api_trace},
            {"ROCPROF_HIP_COMPILER_API_TRACE", hip_compiler_api_trace},
            {"ROCPROF_RCCL_API_TRACE", rccl_api_trace},
            {"ROCPROF_ROCDECODE_API_TRACE", rocdecode_api_trace},
            {"ROCPROF_ROCJPEG_API_TRACE", rocjpeg_api_trace},
            {"ROCPROF_ADVANCED_THREAD_TRACE", advanced_thread_trace},
            {"ROCPROF_PC_SAMPLING_METHOD",
             pc_sampling_method_value != ROCPROFILER_PC_SAMPLING_METHOD_NONE},
            {"ROCPROF_COLLECTION_PERIOD", !collection_periods.empty()},
            {"ROCPROF_COUNTERS", !counters.empty()},
            {"ROCPROF_EXTRA_COUNTERS_CONTENTS", !extra_counters_contents.empty()},
        };

        for(const auto& itr : incompatible)
        {
            ROCP_FATAL_IF(itr.second)
                << "ROCPROF_LITE_TRACE only supports kernel dispatch tracing; disable "
                << itr.first;
        }
    }

    // Benchmarking Enable/Disable
    if(!benchmark_mode_env.empty())
    {
        const auto valid_options = std::unordered_map<std::string_view, config::benchmark>{
            {"disabled-sdk-contexts", benchmark::disabled_contexts_overhead},
            {"sdk-buffer-overhead", benchmark::sdk_buffered_overhead},
            {"sdk-callback-overhead", benchmark::sdk_callback_overhead},
            {"tool-runtime-overhead", benchmark::tool_runtime_overhead},
            {"execution-profile", benchmark::execution_profile},
        };

        ROCP_FATAL_IF(valid_options.count(benchmark_mode_env) == 0)
            << fmt::format("Invalid value for ROCPROF_BENCHMARK_MODE: {}", benchmark_mode_env);

        benchmark_mode = valid_options.at(benchmark_mode_env);
    }
}

std::string
format_name(std::string_view _name, const config& _cfg)
{
    if(!_cfg.demangle && !_cfg.truncate) return std::string{_name};

    // truncating requires demangling first so always demangle
    if(auto kpos = _name.rfind(".kd"); kpos < _name.length() && kpos + 3 == _name.length())
        _name = _name.substr(0, kpos);
    auto _demangled_name = common::cxx_demangle(_name);

    if(_cfg.truncate) return common::truncate_name(_demangled_name);

    return _demangled_name;
}

void
initialize()
{
    (void) get_config<config_context::global>();
}
}  // namespace tool
}  // namespace rocprofiler
