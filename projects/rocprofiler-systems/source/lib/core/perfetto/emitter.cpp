// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/perfetto/emitter.hpp"

#include "common/clocks.hpp"
#include "core/node_info.hpp"

#include <cstdint>
#include <string>
#include <unordered_set>

#include <perfetto.h>
#include <unistd.h>

namespace rocprofsys::core::perfetto
{
namespace
{
::perfetto::Track
make_synthetic_process_track(int pid)
{
    const auto seed = std::hash<std::string>{}(std::string{ "rocprofsys_process" });
    const auto uuid = hash_combine_all(seed, static_cast<std::int64_t>(pid));
    return ::perfetto::Track{ uuid };
}
}  // namespace

::perfetto::Track
get_active_process_track()
{
    const auto pid = get_emitting_pid();
    if(pid <= 0)
    {
        return ::perfetto::ProcessTrack::Current();
    }
    if(pid == static_cast<int>(::getpid()))
    {
        return ::perfetto::ProcessTrack::Current();
    }
    return make_synthetic_process_track(pid);
}

void
ensure_synthetic_process_track_emitted(int pid)
{
    if(pid <= 0)
    {
        return;
    }
    if(pid == static_cast<int>(::getpid()))
    {
        return;
    }

    static thread_local std::unordered_set<int> emitted{};
    if(!emitted.insert(pid).second)
    {
        return;
    }

    auto const track = make_synthetic_process_track(pid);
    auto       desc  = track.Serialize();
    desc.mutable_process()->set_pid(pid);
    ::perfetto::TrackEvent::SetTrackDescriptor(track, desc);
}

void
emit_system_info_packet(const node_info& info)
{
    ::perfetto::TrackEvent::Trace([&](::perfetto::TrackEvent::TraceContext ctx) {
        auto  packet  = ctx.NewTracePacket();
        auto* utsname = packet->set_system_info()->set_utsname();
        utsname->set_sysname(info.system_name);
        utsname->set_release(info.release);
        utsname->set_version(info.version);
        utsname->set_machine(info.machine);
    });
}

void
fill_clock_snapshot_packet(::perfetto::protos::pbzero::TracePacket& packet,
                           std::uint64_t boottime_ns, std::uint64_t realtime_ns)
{
    constexpr auto k_boottime_id =
        static_cast<std::uint32_t>(::perfetto::protos::pbzero::BUILTIN_CLOCK_BOOTTIME);
    static_assert(clocks::timeline::k_timeline_clock_id == CLOCK_BOOTTIME,
                  "Perfetto labels timeline timestamps as BUILTIN_CLOCK_BOOTTIME");
    constexpr auto k_realtime_id =
        static_cast<std::uint32_t>(::perfetto::protos::pbzero::BUILTIN_CLOCK_REALTIME);

    packet.set_timestamp(boottime_ns);
    // Without timestamp_clock_id, the sequence's incremental clock would read
    // boottime_ns as a delta instead of an absolute timestamp.
    packet.set_timestamp_clock_id(k_boottime_id);

    auto* snapshot = packet.set_clock_snapshot();

    auto* boottime_clock = snapshot->add_clocks();
    boottime_clock->set_clock_id(k_boottime_id);
    boottime_clock->set_timestamp(boottime_ns);

    auto* realtime_clock = snapshot->add_clocks();
    realtime_clock->set_clock_id(k_realtime_id);
    realtime_clock->set_timestamp(realtime_ns);
}

void
emit_clock_snapshot_packet(std::uint64_t boottime_ns, std::uint64_t realtime_ns)
{
    ::perfetto::TrackEvent::Trace([&](::perfetto::TrackEvent::TraceContext ctx) {
        auto packet = ctx.NewTracePacket();
        fill_clock_snapshot_packet(*packet, boottime_ns, realtime_ns);
    });
}
}  // namespace rocprofsys::core::perfetto
