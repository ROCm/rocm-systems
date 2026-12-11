// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/perfetto/emitter.hpp"

#include <gtest/gtest.h>
#include <perfetto.h>

#include <cstdint>
#include <map>
#include <vector>

namespace
{
namespace pbzero = ::perfetto::protos::pbzero;

// Uptime of about 59 days.
constexpr std::uint64_t k_boottime_ns = 5'084'580'500'000'000;
// Wall-clock nanoseconds
constexpr std::uint64_t k_realtime_ns = 1'796'800'000'000'001'000;

constexpr auto k_boottime_id = static_cast<std::uint32_t>(pbzero::BUILTIN_CLOCK_BOOTTIME);
constexpr auto k_realtime_id = static_cast<std::uint32_t>(pbzero::BUILTIN_CLOCK_REALTIME);

std::vector<std::uint8_t>
encode_clock_snapshot_packet()
{
    protozero::HeapBuffered<pbzero::TracePacket> packet;
    rocprofsys::core::perfetto::fill_clock_snapshot_packet(*packet.get(), k_boottime_ns,
                                                           k_realtime_ns);
    return packet.SerializeAsArray();
}

// Maps clock ID to timestamp for every clock in the packet's ClockSnapshot.
std::map<std::uint32_t, std::uint64_t>
decode_clocks(const pbzero::TracePacket::Decoder& packet)
{
    std::map<std::uint32_t, std::uint64_t> clocks;
    const pbzero::ClockSnapshot::Decoder   snapshot{ packet.clock_snapshot() };
    for(auto clock_bytes = snapshot.clocks(); clock_bytes; ++clock_bytes)
    {
        const pbzero::ClockSnapshot::Clock::Decoder clock{ *clock_bytes };
        clocks.emplace(clock.clock_id(), clock.timestamp());
    }
    return clocks;
}
}  // namespace

TEST(clock_snapshot_packet_test, pairs_boottime_with_realtime)
{
    const auto                         bytes = encode_clock_snapshot_packet();
    const pbzero::TracePacket::Decoder packet{ bytes.data(), bytes.size() };
    ASSERT_TRUE(packet.has_clock_snapshot());

    const auto clocks = decode_clocks(packet);

    const std::map<std::uint32_t, std::uint64_t> expected{
        { k_boottime_id, k_boottime_ns }, { k_realtime_id, k_realtime_ns }
    };
    EXPECT_EQ(clocks, expected);
}

// The TrackEvent sequence defaults to its incremental clock, so the packet must name
// BOOTTIME itself.
TEST(clock_snapshot_packet_test, stamps_the_packet_in_boottime)
{
    const auto                         bytes = encode_clock_snapshot_packet();
    const pbzero::TracePacket::Decoder packet{ bytes.data(), bytes.size() };

    EXPECT_EQ(packet.timestamp(), k_boottime_ns);
    EXPECT_EQ(packet.timestamp_clock_id(), k_boottime_id);
}
