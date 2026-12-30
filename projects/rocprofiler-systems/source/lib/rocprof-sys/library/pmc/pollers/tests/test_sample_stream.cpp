// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/agent.hpp"
#include "core/collection/counter_schema.hpp"
#include "core/collection/tests/fake_sink.hpp"
#include "library/pmc/pollers/sample_stream.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace rocprofsys::pmc::pollers
{
namespace
{
using collection::testing::fake_sink;

constexpr std::size_t   k_device    = 3;
constexpr std::uint64_t k_timestamp = 1000;
constexpr double        k_value     = 42.0;
constexpr int           k_thrown    = 7;

struct test_stream
{
    sample_stream samples;
};

[[nodiscard]] collection::counter_schema
make_schema()
{
    collection::column_spec column;
    column.symbol   = "temp";
    column.pmc_name = "temp";
    return { .agent          = agent_type::gpu,
             .agent_index    = 0,
             .target_arch    = "GPU",
             .event_category = "amd_smi",
             .columns        = { column } };
}

[[nodiscard]] test_stream
open_stream(fake_sink& sink, std::string_view source)
{
    test_stream stream;
    stream.samples.open(make_schema(), sink, source, k_device);
    return stream;
}
}  // namespace

TEST(sample_stream, open_registers_the_schema_and_sizes_the_sample_with_no_value)
{
    fake_sink sink;

    const auto stream = open_stream(sink, "cpu");

    EXPECT_EQ(sink.schemas().size(), 1U);
    ASSERT_EQ(stream.samples.values.size(), 1U);
    EXPECT_TRUE(std::isnan(stream.samples.values.front()));
}

TEST(sample_stream, read_returns_what_fill_returns_and_keeps_the_device)
{
    fake_sink sink;
    auto      stream = open_stream(sink, "cpu");

    EXPECT_TRUE(stream.samples.read([] { return true; }));
    EXPECT_FALSE(stream.samples.read([] { return false; }));

    EXPECT_FALSE(stream.samples.failed);
}

TEST(sample_stream, std_exception_disables_the_device)
{
    fake_sink  sink;
    auto       stream = open_stream(sink, "gpu_smi");
    int        reads  = 0;
    const auto fill   = [&reads]() -> bool {
        ++reads;
        throw std::runtime_error("device lost");
    };

    EXPECT_FALSE(stream.samples.read(fill));
    EXPECT_FALSE(stream.samples.read(fill));

    EXPECT_TRUE(stream.samples.failed);
    EXPECT_EQ(reads, 1);
}

TEST(sample_stream, non_std_exception_disables_the_device)
{
    fake_sink sink;
    auto      stream = open_stream(sink, "nic_smi");

    EXPECT_FALSE(stream.samples.read(
        []() -> bool { std::rethrow_exception(std::make_exception_ptr(k_thrown)); }));

    EXPECT_TRUE(stream.samples.failed);
}

TEST(sample_stream, poll_streams_writes_only_the_samples_that_were_filled)
{
    fake_sink                sink;
    std::vector<test_stream> streams;
    streams.push_back(open_stream(sink, "filled"));
    streams.push_back(open_stream(sink, "empty"));
    streams.push_back(open_stream(sink, "failed"));
    streams[2].samples.failed = true;
    const auto fill           = [&streams](test_stream& stream) {
        if(&stream == &streams[1])
        {
            return false;
        }
        stream.samples.values.front() = k_value;
        return true;
    };

    poll_streams(streams, k_timestamp, sink, fill);

    const auto samples = sink.samples();
    ASSERT_EQ(samples.size(), 1U);
    EXPECT_EQ(samples.front().timestamp, k_timestamp);
    EXPECT_EQ(samples.front().values, std::vector<double>{ k_value });
}
}  // namespace rocprofsys::pmc::pollers
