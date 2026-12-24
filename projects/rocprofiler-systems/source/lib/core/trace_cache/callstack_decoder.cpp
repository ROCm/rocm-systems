// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/trace_cache/callstack_decoder.hpp"
#include "common/path.hpp"
#include "core/config.hpp"
#include "core/trace_cache/sample_type.hpp"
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
    // The module that held the address when the strings were made (empty path: none),
    // and the set of loaded modules for which this was last checked.
    std::string                             module_path;
    std::uint64_t                           module_base = 0;
    services::callstack::module_map::set_id checked_for;
};
}  // namespace

std::vector<std::string>
get_callstack_skipped_module_prefixes()
{
    if(config::get_sampling_keep_internal())
    {
        return {};
    }
    return { std::string{ k_rocprof_sys_library_prefix } };
}

struct callstack_decoder::impl : services::callstack::record_handler_interface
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

    // Unwinds a raw snapshot.
    void on_snapshot(const services::callstack::snapshot_record& snapshot) override
    {
        unwinder.set_time(snapshot.timestamp_ns);
        auto const count = unwinder.unwind(
            services::callstack::machine_snapshot{ .regs       = snapshot.regs.data(),
                                                   .stack_addr = snapshot.stack_addr,
                                                   .stack      = snapshot.stack },
            frame_buffer);
        auto frames = std::vector<std::uint64_t>(frame_buffer.begin(),
                                                 frame_buffer.begin() +
                                                     static_cast<std::ptrdiff_t>(count));
        if(frames.empty())
        {
            // Nothing unwound: the innermost address alone, so the sample is not lost.
            frames.push_back(snapshot.regs[services::callstack::k_perf_slot_rip]);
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

        symbolize(frames, timestamp_ns);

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

    // Names the addresses not seen before, each against the modules loaded when this
    // sample was taken. Later samples reuse the cached strings, unless another module
    // holds the address at their time (dlclose, then dlopen at the same place).
    void symbolize(const std::vector<std::uint64_t>& frames, std::uint64_t timestamp_ns)
    {
        auto const modules_now = modules.set_id_at(timestamp_ns);
        for(auto const address : frames)
        {
            auto const [entry, is_new] = frame_cache.try_emplace(address);
            auto& frame                = entry->second;
            if(!is_new && frame.checked_for == modules_now)
            {
                continue;
            }
            auto const module      = modules.resolve(address, timestamp_ns);
            auto const module_path = module ? module->path : std::string{};
            auto const module_base = module ? module->base_va : std::uint64_t{ 0 };
            frame.checked_for      = modules_now;
            if(!is_new && frame.module_path == module_path &&
               frame.module_base == module_base)
            {
                continue;
            }
            auto name = module ? symbols.resolve(*module, address) : std::string{};
            if(name.empty())
            {
                name = fmt::format("0x{:x}", address);
            }
            nlohmann::json call_stack;
            call_stack["name"] = name;
            call_stack["pc"]   = fmt::format("{:X}", address);
            call_stack["file"] = module_path;
            // A path or symbol name that is not valid UTF-8 gets U+FFFD instead of a
            // throw.
            frame.call_stack =
                call_stack.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
            frame.name        = std::move(name);
            frame.skipped     = module && is_skipped_module(module_path);
            frame.module_path = module_path;
            frame.module_base = module_base;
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
    std::unordered_map<std::uint64_t, frame_strings> frame_cache;
    // Timestamp of each thread's previous sample, by tid.
    std::unordered_map<std::uint32_t, std::uint64_t> previous_timestamp;
};

callstack_decoder::callstack_decoder(on_slice_fn                on_slice,
                                     std::vector<std::string>   skipped_module_prefixes,
                                     std::vector<std::uint64_t> sampling_resumes)
: m_impl{ std::make_unique<impl>(std::move(on_slice), std::move(skipped_module_prefixes),
                                 std::move(sampling_resumes)) }
{}

callstack_decoder::~callstack_decoder() = default;

void
callstack_decoder::feed(const callstack_chunk& chunk)
{
    m_impl->reader.feed(std::as_bytes(std::span{ chunk.bytes }), *m_impl);
}
}  // namespace rocprofsys::trace_cache
