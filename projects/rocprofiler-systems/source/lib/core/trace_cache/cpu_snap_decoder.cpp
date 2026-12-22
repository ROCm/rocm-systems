// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/trace_cache/cpu_snap_decoder.hpp"
#include "common/path.hpp"
#include "core/config.hpp"
#include "core/trace_cache/sample_type.hpp"
#include "logger/debug.hpp"
#include "rocprofiler-systems/categories.h"
#include "services/callstack/dwarf_unwinder.hpp"
#include "services/callstack/frame_limits.hpp"
#include "services/callstack/machine_snapshot.hpp"
#include "services/callstack/module_map.hpp"
#include "services/callstack/perf_regs.hpp"
#include "services/callstack/reader.hpp"
#include "services/callstack/records.hpp"
#include "services/callstack/snapshot_codec.hpp"
#include "services/callstack/symbols/symbolizer.hpp"

#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocprofsys::trace_cache
{
namespace
{
// Name of category::timer_sampling (core/categories.hpp), which the perfetto processor
// matches to pick the track category.
constexpr std::string_view k_timer_sampling_category = "timer_sampling";

constexpr std::string_view k_rocprof_sys_library_prefix = "librocprof-sys";

// A frame's slice name and its call_stack JSON, as the old sampler writes them
// (library/sampling.cpp, generate_call_stack_json).
struct frame_strings
{
    std::string name;
    std::string call_stack;
    bool        skipped = false;
};
}  // namespace

std::vector<std::string>
get_cpu_snap_skipped_module_prefixes()
{
    if(config::get_sampling_keep_internal())
    {
        return {};
    }
    return { std::string{ k_rocprof_sys_library_prefix } };
}

struct cpu_snap_decoder::impl : services::callstack::record_handler_interface
{
    impl(on_slice_fn on_slice_in, std::vector<std::string> skipped_module_prefixes_in,
         std::vector<std::uint64_t> sampling_resumes_in)
    : on_slice{ std::move(on_slice_in) }
    , skipped_module_prefixes{ std::move(skipped_module_prefixes_in) }
    , sampling_resumes{ std::move(sampling_resumes_in) }
    {}

    void on_maps_init(const services::callstack::maps_init_record& record) override
    {
        modules.apply(record);
    }

    void on_maps_delta(const services::callstack::maps_delta_record& record) override
    {
        modules.apply(record);
    }

    ~impl() override
    {
        report_comparison();
        LOG_INFO(
            "post-processing: {} snapshots unwound in {:.2f} s; {} addresses named in "
            "{:.2f} s",
            unwound, std::chrono::duration<double>(unwind_time).count(),
            frame_cache.size(), std::chrono::duration<double>(naming_time).count());
    }

    void on_sample(const services::callstack::sample_record& sample) override
    {
        auto frames = reader.resolve_stack(sample.leaf_node_id);
        emit_slices(sample.tid, sample.timestamp_ns, frames);
        // With unwind_mode::both the snapshot of the same sample comes next.
        runtime_stacks[sample.tid] = { .timestamp_ns = sample.timestamp_ns,
                                       .frames       = std::move(frames) };
    }

    // Unwinds a raw snapshot. If its sample was also unwound at run time, only compares
    // the two stacks.
    void on_snapshot(const services::callstack::snapshot_record& snapshot) override
    {
        auto const unwind_start  = std::chrono::steady_clock::now();
        auto const outside_reads = unwinder.live_stack_read_samples();
        unwinder.set_time(snapshot.timestamp_ns);
        auto const count = unwinder.unwind(
            services::callstack::machine_snapshot{ .ready_frames = {},
                                                   .regs         = snapshot.regs.data(),
                                                   .stack_addr   = snapshot.stack_addr,
                                                   .stack        = snapshot.stack },
            frame_buffer);
        unwind_time += std::chrono::steady_clock::now() - unwind_start;
        ++unwound;
        auto frames = std::vector<std::uint64_t>(frame_buffer.begin(),
                                                 frame_buffer.begin() +
                                                     static_cast<std::ptrdiff_t>(count));
        if(frames.empty())
        {
            // As the worker does: the innermost address alone.
            frames.push_back(snapshot.regs[services::callstack::k_perf_slot_rip]);
        }

        auto const runtime = runtime_stacks.find(snapshot.tid);
        if(runtime != runtime_stacks.end() &&
           runtime->second.timestamp_ns == snapshot.timestamp_ns)
        {
            bool const left_the_copy = unwinder.live_stack_read_samples() > outside_reads;
            compare(runtime->second.frames, frames, left_the_copy, snapshot);
            return;
        }
        emit_slices(snapshot.tid, snapshot.timestamp_ns, frames);
    }

    void emit_slices(std::uint32_t tid, std::uint64_t timestamp_ns,
                     const std::vector<std::uint64_t>& frames)
    {
        auto const [previous, is_first] =
            previous_timestamp.try_emplace(tid, timestamp_ns);
        auto const previous_ns = std::exchange(previous->second, timestamp_ns);
        auto const start       = slice_start(sampling_resumes, previous_ns, timestamp_ns);
        if(is_first)
        {
            return;
        }

        auto const naming_start = std::chrono::steady_clock::now();
        symbolize(frames, timestamp_ns);
        naming_time += std::chrono::steady_clock::now() - naming_start;

        auto const track_name = fmt::format("Thread {}", tid);
        for(auto const address : frames | std::views::reverse)
        {
            auto const& frame = frame_cache.at(address);
            if(frame.skipped)
            {
                continue;
            }
            on_slice(backtrace_region_sample{
                static_cast<std::uint32_t>(ROCPROFSYS_CATEGORY_TIMER_SAMPLING), tid,
                track_name, frame.name, start, timestamp_ns, k_timer_sampling_category,
                frame.call_stack, std::string_view{}, "{}" });
        }
    }

    // Experiment: how the stacks unwound here differ from the run-time ones.
    struct comparison
    {
        std::size_t compared       = 0;
        std::size_t identical      = 0;
        std::size_t shorter_copy   = 0;  // a prefix; the unwind left the stack copy
        std::size_t shorter_other  = 0;  // a prefix for another reason
        std::size_t longer         = 0;  // the run-time stack is a prefix
        std::size_t different_copy = 0;  // different; the unwind left the stack copy
        std::size_t different      = 0;
        std::size_t missing_frames = 0;  // in shorter_copy
        std::size_t examples       = 0;
    };

    void compare(const std::vector<std::uint64_t>& runtime,
                 const std::vector<std::uint64_t>& offline, bool left_the_copy,
                 const services::callstack::snapshot_record& snapshot)
    {
        ++counts.compared;
        auto const [runtime_rest, offline_rest] = std::ranges::mismatch(runtime, offline);
        bool const runtime_ended                = runtime_rest == runtime.end();
        bool const offline_ended                = offline_rest == offline.end();
        if(runtime_ended && offline_ended)
        {
            ++counts.identical;
            return;
        }
        auto& kind =
            offline_ended   ? (left_the_copy ? counts.shorter_copy : counts.shorter_other)
            : runtime_ended ? counts.longer
                            : (left_the_copy ? counts.different_copy : counts.different);
        ++kind;
        if(&kind == &counts.shorter_copy)
        {
            counts.missing_frames += runtime.size() - offline.size();
        }

        constexpr std::size_t k_max_examples = 12;
        if(&kind == &counts.shorter_copy || counts.examples >= k_max_examples)
        {
            return;
        }
        ++counts.examples;
        LOG_WARNING(
            "unwind comparison: thread {} at {}: {} (left the copy: {}), run time "
            "{} frames, post-processing {} frames, {} equal\n  run time:        "
            "{}\n  post-processing: {}",
            snapshot.tid, snapshot.timestamp_ns,
            offline_ended   ? "shorter"
            : runtime_ended ? "longer"
                            : "different",
            left_the_copy, runtime.size(), offline.size(), runtime_rest - runtime.begin(),
            describe(runtime, runtime_rest - runtime.begin(), snapshot),
            describe(offline, offline_rest - offline.begin(), snapshot));
    }

    // The frames around the first one that differs, named.
    std::string describe(const std::vector<std::uint64_t>& frames, std::ptrdiff_t first,
                         const services::callstack::snapshot_record& snapshot)
    {
        constexpr std::ptrdiff_t k_before = 2;
        constexpr std::ptrdiff_t k_after  = 4;
        symbolize(frames, snapshot.timestamp_ns);
        std::string text;
        auto const  size = static_cast<std::ptrdiff_t>(frames.size());
        for(auto i = std::max(std::ptrdiff_t{ 0 }, first - k_before);
            i < std::min(size, first + k_after); ++i)
        {
            auto const address = frames[static_cast<std::size_t>(i)];
            text += fmt::format("{}[{}] 0x{:x} {:.60}", text.empty() ? "" : " < ", i,
                                address, frame_cache.at(address).name);
        }
        return text.empty() ? "(end)" : text;
    }

    void report_comparison() const
    {
        if(counts.compared == 0)
        {
            return;
        }
        LOG_INFO(
            "unwind comparison: {} samples: {} identical, {} shorter because of the "
            "copy size ({} frames missing in all), {} shorter otherwise, {} longer, {} "
            "different after leaving the copy, {} different otherwise",
            counts.compared, counts.identical, counts.shorter_copy, counts.missing_frames,
            counts.shorter_other, counts.longer, counts.different_copy, counts.different);
    }

    // Names the addresses not seen before, each against the modules loaded when this
    // sample was taken. Later samples reuse the cached strings.
    void symbolize(const std::vector<std::uint64_t>& frames, std::uint64_t timestamp_ns)
    {
        for(auto const address : frames)
        {
            if(frame_cache.contains(address))
            {
                continue;
            }
            auto const module = modules.resolve(address, timestamp_ns);
            auto       name = module ? symbols.resolve(*module, address) : std::string{};
            if(name.empty())
            {
                name = fmt::format("0x{:x}", address);
            }
            auto const     skipped = module && is_skipped_module(module->path);
            nlohmann::json call_stack;
            call_stack["name"] = name;
            call_stack["pc"]   = fmt::format("{:X}", address);
            call_stack["file"] = module ? module->path : std::string{};
            // A path or symbol name that is not valid UTF-8 gets U+FFFD instead of a
            // throw.
            frame_cache.emplace(
                address, frame_strings{ .name       = std::move(name),
                                        .call_stack = call_stack.dump(
                                            -1, ' ', false,
                                            nlohmann::json::error_handler_t::replace),
                                        .skipped = skipped });
        }
    }

    [[nodiscard]] bool is_skipped_module(std::string_view module_path) const
    {
        auto const file_name = path::filename(module_path);
        return std::ranges::any_of(skipped_module_prefixes,
                                   [&file_name](const std::string& prefix) {
                                       return file_name.starts_with(prefix);
                                   });
    }

    on_slice_fn                 on_slice;
    std::vector<std::string>    skipped_module_prefixes;
    std::vector<std::uint64_t>  sampling_resumes;
    services::callstack::reader reader;
    // Modules loaded over time, from the stream's maps records.
    services::callstack::module_map          modules;
    services::callstack::symbols::symbolizer symbols;
    // Unwinds raw snapshots, with the modules of `modules`.
    services::callstack::dwarf_unwinder unwinder{ modules };
    std::vector<std::uint64_t>          frame_buffer =
        std::vector<std::uint64_t>(services::callstack::k_default_callchain_depth);
    struct runtime_stack
    {
        std::uint64_t              timestamp_ns = 0;
        std::vector<std::uint64_t> frames;
    };
    // Each thread's last stack unwound at run time, for the comparison.
    std::unordered_map<std::uint32_t, runtime_stack> runtime_stacks;
    comparison                                       counts;
    std::size_t                                      unwound = 0;
    std::chrono::steady_clock::duration              unwind_time{};
    std::chrono::steady_clock::duration              naming_time{};
    std::unordered_map<std::uint64_t, frame_strings> frame_cache;
    // Timestamp of each thread's previous sample, by tid.
    std::unordered_map<std::uint32_t, std::uint64_t> previous_timestamp;
};

cpu_snap_decoder::cpu_snap_decoder(on_slice_fn                on_slice,
                                   std::vector<std::string>   skipped_module_prefixes,
                                   std::vector<std::uint64_t> sampling_resumes)
: m_impl{ std::make_unique<impl>(std::move(on_slice), std::move(skipped_module_prefixes),
                                 std::move(sampling_resumes)) }
{}

cpu_snap_decoder::~cpu_snap_decoder() = default;

void
cpu_snap_decoder::feed(const cpu_snap_sample& chunk)
{
    m_impl->reader.feed(std::as_bytes(std::span{ chunk.bytes }), *m_impl);
}
}  // namespace rocprofsys::trace_cache
