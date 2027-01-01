// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/trace_cache/sample_type.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rocprofsys::trace_cache
{
/// When a sample was taken, and the CPU time that its thread used since the previous one.
struct sample_time
{
    std::uint64_t timestamp_ns = 0;
    std::uint64_t cpu_time_ns  = 0;
};

/**
 * @brief Calculates the start of the slice that ends at the sample @p current.
 *
 * The slice is as long as the sample's CPU time. The time between it and the previous
 * sample stays empty: the thread waited, or sampling was paused.
 *
 * It never starts before the previous sample. The sampler reads the two clocks one after
 * the other, so the CPU time can be slightly longer than the time between the samples.
 *
 * @param previous_ns  The thread's previous sample, 0 for its first one.
 * @param current      The current sample.
 */
[[nodiscard]] constexpr std::uint64_t
slice_start(std::uint64_t previous_ns, const sample_time& current)
{
    return std::max(previous_ns, current.timestamp_ns - current.cpu_time_ns);
}

/**
 * @brief Module prefixes whose frames every processor's callstack_decoder leaves out.
 *
 * Empty when ROCPROFSYS_SAMPLING_KEEP_INTERNAL is ON, otherwise rocprof-sys's own
 * libraries and librocprofiler-sdk.so. All outputs use this list, so they show the same
 * call stacks.
 */
[[nodiscard]] std::vector<std::string>
get_callstack_skipped_module_prefixes();

/**
 * @brief Turns one process's call-stack chunks into backtrace_region_sample records.
 *
 * Feed the chunks of a single process in store order, starting with the first one.
 * The chunks hold raw snapshots; each is unwound here (dwarf_unwinder). Every sample
 * becomes one slice per frame, outermost frame first, from slice_start() to this sample;
 * a wait or a pause stays empty. Frames are named by the call-stack sampler's symbolizer
 * (in-process, libdwfl), resolved against the modules loaded when the sample was taken;
 * an address it cannot name keeps "0x<address>". The call_stack JSON carries name, pc
 * and binary path, as the old sampler writes it. Frames whose module file name starts
 * with one of the given prefixes are left out; the frames around them stay.
 */
class callstack_decoder
{
public:
    /// Receives each slice. The sample's string views are valid only during the call.
    using on_slice_fn = std::function<void(const backtrace_region_sample&)>;

    /**
     * @param on_slice                Receives each slice.
     * @param skipped_module_prefixes Frames whose module file name starts with one of
     *                                these are left out; empty keeps every frame.
     */
    callstack_decoder(on_slice_fn              on_slice,
                      std::vector<std::string> skipped_module_prefixes);
    ~callstack_decoder();

    callstack_decoder(const callstack_decoder&)            = delete;
    callstack_decoder& operator=(const callstack_decoder&) = delete;
    callstack_decoder(callstack_decoder&&)                 = delete;
    callstack_decoder& operator=(callstack_decoder&&)      = delete;

    /// Decodes @p chunk and emits the slices it completes.
    /// @throws std::runtime_error if the chunk is malformed (see
    /// services::callstack::reader).
    void feed(const callstack_chunk& chunk);

private:
    struct impl;
    std::unique_ptr<impl> m_impl;
};
}  // namespace rocprofsys::trace_cache
