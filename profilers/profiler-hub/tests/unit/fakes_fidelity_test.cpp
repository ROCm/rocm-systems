// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// SFK: proof that the fakes agree with the real collaborators when told to behave
// normally (plan 4.A.2, rows FK-01 .. FK-05 and FK-11). A failing row here means a later
// fake-driven row is not evidence of anything.

#include "fakes/fake_input_file.hpp"
#include "kineto_fixture.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO
#    include "fakes/fake_gzip.hpp"
#    include "fakes/trace_builder.hpp"
#    include "formats/pytorch/kineto_loader.hpp"
#    include "formats/pytorch/kineto_probe.hpp"
#    include "formats/pytorch/kineto_production.hpp"
#    include "formats/pytorch/pytorch_store.hpp"
#endif

namespace profiler_hub::test
{
namespace
{

// The ten bytes of FK-04: 0 1 2 ... 9.
std::string
ten_bytes()
{
    std::string text;
    for(char c = 0; c < 10; ++c)
    {
        text.push_back(c);
    }
    return text;
}

// The sizes that successive read(chunk) calls return, until a read returns 0, and the
// bytes they delivered.
struct read_run_t
{
    std::vector<std::size_t> counts;
    std::string              bytes;
};

read_run_t
read_all(pytorch::input_file& file, std::size_t chunk)
{
    read_run_t        run;
    std::vector<char> buffer(chunk);
    while(true)
    {
        const auto n = file.read(buffer.data(), buffer.size());
        run.counts.push_back(n);
        run.bytes.append(buffer.data(), n);
        if(n == 0) break;
    }
    return run;
}

}  // namespace

// FK-04: a fake input_file returns fewer bytes than asked for only at end of data or
// after the scripted failure, and rewind restores what was consumed.
TEST(FakeFidelity, FakeInputFileHasFreadSemantics)
{
    fake_file_system fs;
    fs.add("ten", bytes_of(ten_bytes()));
    fs.add("ten_fails_at_6", bytes_of(ten_bytes()).fails_at(6));

    {
        auto file = fs.open_read("ten");
        ASSERT_NE(file, nullptr);
        char buffer[16] = {};
        EXPECT_EQ(file->read(buffer, 4), 4U);
        EXPECT_EQ(std::string(buffer, 4), ten_bytes().substr(0, 4));
        EXPECT_EQ(file->read(buffer, 4), 4U);
        EXPECT_EQ(std::string(buffer, 4), ten_bytes().substr(4, 4));
        EXPECT_EQ(file->read(buffer, 4), 2U);
        EXPECT_EQ(std::string(buffer, 2), ten_bytes().substr(8, 2));
        EXPECT_EQ(file->read(buffer, 4), 0U);
        EXPECT_FALSE(file->read_error()) << "a clean end of data is not a read failure";

        EXPECT_TRUE(file->rewind());
        EXPECT_EQ(file->read(buffer, 10), 10U);
        EXPECT_EQ(std::string(buffer, 10), ten_bytes());
        EXPECT_FALSE(file->read_error());
    }

    {
        auto file = fs.open_read("ten_fails_at_6");
        ASSERT_NE(file, nullptr);
        char buffer[16] = {};
        EXPECT_EQ(file->read(buffer, 4), 4U);
        EXPECT_FALSE(file->read_error()) << "the failure is not reached yet";
        EXPECT_EQ(file->read(buffer, 4), 2U) << "stops at the failing byte";
        EXPECT_EQ(std::string(buffer, 2), ten_bytes().substr(4, 2));
        EXPECT_TRUE(file->read_error());
        EXPECT_EQ(file->read(buffer, 4), 0U);
        EXPECT_TRUE(file->read_error());
    }

    // No read is short before the end of data, whatever the chunk.
    for(const std::size_t chunk : { 1U, 3U, 5U, 7U, 10U, 11U })
    {
        SCOPED_TRACE("chunk " + std::to_string(chunk));
        auto file = fs.open_read("ten");
        ASSERT_NE(file, nullptr);
        const auto run = read_all(*file, chunk);
        EXPECT_EQ(run.bytes, ten_bytes());
        for(std::size_t i = 0; i + 2 < run.counts.size(); ++i)
        {
            EXPECT_EQ(run.counts[i], chunk) << "read " << i << " was short mid-stream";
        }
        EXPECT_EQ(run.counts.back(), 0U);
    }
}

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO

namespace
{

using pytorch::gzip_buffers_t;
using pytorch::gzip_status_t;

class KinetoFakeFidelity : public KinetoFixture
{
protected:
    [[nodiscard]] static std::string g1()
    {
        return data_path(kineto_guard_file).string();
    }

    // The input_buf of the loader, reduced to its gzip path: the same loop that feeds a
    // stream (fill_gzip), so two codecs can be compared call by call.
    struct drive_t
    {
        std::string                output;
        std::vector<gzip_status_t> statuses;
        std::string                error;
    };

    static drive_t drive(const pytorch::file_system& fs,
                         const pytorch::gzip_codec&  codec,
                         const std::string&          path,
                         std::size_t                 chunk)
    {
        drive_t result;
        auto    file   = fs.open_read(path);
        auto    stream = codec.open_stream();
        if(!file || !stream)
        {
            result.error = "no file or no stream";
            return result;
        }
        std::vector<unsigned char> in(chunk);
        std::vector<char>          out(chunk);
        gzip_buffers_t             buffers{};
        bool                       member_ended = false;
        while(true)
        {
            if(buffers.avail_in == 0)
            {
                buffers.avail_in = file->read(in.data(), in.size());
                buffers.next_in  = in.data();
                if(buffers.avail_in == 0)
                {
                    if(!member_ended) result.error = "unexpected end of gzip stream";
                    return result;
                }
            }
            if(member_ended)
            {
                while(buffers.avail_in != 0 && *buffers.next_in == 0)
                {
                    ++buffers.next_in;
                    --buffers.avail_in;
                }
                if(buffers.avail_in == 0) continue;
                stream->reset();
                member_ended = false;
            }
            buffers.next_out  = reinterpret_cast<unsigned char*>(out.data());
            buffers.avail_out = out.size();
            const auto status = stream->inflate(buffers);
            result.statuses.push_back(status);
            if(status != gzip_status_t::ok && status != gzip_status_t::stream_end)
            {
                const char* message = stream->message();
                result.error        = message != nullptr ? message : "inflate failed";
                return result;
            }
            if(status == gzip_status_t::stream_end) member_ended = true;
            result.output.append(out.data(), out.size() - buffers.avail_out);
        }
    }
};

std::string
status_text(const std::vector<gzip_status_t>& statuses)
{
    std::string text;
    for(const auto s : statuses)
    {
        text.push_back(static_cast<char>('0' + static_cast<int>(s)));
    }
    return text;
}

}  // namespace

// FK-01: the hand-built F-MIN equals what the loader makes of F-MIN's JSON text.
TEST_F(KinetoFakeFidelity, TraceBuilderMinEqualsLoadedJson)
{
    const auto path   = write_text(per_test_dir(), "f_min.json", f_min_json());
    const auto loaded = pytorch::load_kineto(path.string(),
                                             {},
                                             pytorch::production_file_system(),
                                             pytorch::production_gzip_codec());
    EXPECT_TRUE(traces_equal(f_min_trace(), loaded));
}

// FK-02: the same for F-GPU and F-TABLE.
TEST_F(KinetoFakeFidelity, TraceBuilderGpuAndTableEqualLoadedJson)
{
    {
        SCOPED_TRACE("F-GPU");
        const auto path   = write_text(per_test_dir(), "f_gpu.json", f_gpu_json());
        const auto loaded = pytorch::load_kineto(path.string(),
                                                 {},
                                                 pytorch::production_file_system(),
                                                 pytorch::production_gzip_codec());
        EXPECT_TRUE(traces_equal(f_gpu_trace(), loaded));
    }
    {
        SCOPED_TRACE("F-TABLE");
        const auto path   = write_text(per_test_dir(), "f_table.json", f_table_json());
        const auto loaded = pytorch::load_kineto(path.string(),
                                                 {},
                                                 pytorch::production_file_system(),
                                                 pytorch::production_gzip_codec());
        EXPECT_TRUE(traces_equal(f_table_trace(), loaded));
    }
}

// FK-03: the store derived from a builder fixture equals the store loaded from its file.
TEST_F(KinetoFakeFidelity, DerivedStoreEqualsRealFileStore)
{
    const auto path         = write_text(per_test_dir(), "f_gpu.json", f_gpu_json());
    const auto from_file    = pytorch::load_store(path.string());
    const auto from_builder = pytorch::derive_store(f_gpu_trace());
    EXPECT_TRUE(stores_equal(from_builder, from_file));

    // Facts of plan 3.1 (F-GPU), read off the builder's store and not off the loader's,
    // so a builder and a loader that are wrong in the same way do not agree silently.
    ASSERT_EQ(from_builder.tracks.size(), 2U);
    const auto& host = from_builder.tracks[0];
    EXPECT_EQ(host.name, "main");
    EXPECT_EQ(host.pid, 10);
    EXPECT_EQ(host.tid, 11);
    ASSERT_EQ(host.rows.size(), 2U);
    EXPECT_EQ(host.rows[0].start, 100'000U);
    EXPECT_EQ(host.rows[0].end, 150'000U);
    EXPECT_EQ(host.rows[1].start, 110'000U);
    EXPECT_EQ(host.rows[1].end, 120'000U);
    const auto& gpu = from_builder.tracks[1];
    EXPECT_EQ(gpu.name, "GPU 0 / Stream 7");
    EXPECT_EQ(gpu.agent_id, 1U);
    EXPECT_EQ(gpu.stream_id, 7U);
    EXPECT_EQ(gpu.pid, 10) << "a stream belongs to the process that launched its kernel";
    ASSERT_EQ(gpu.rows.size(), 1U);
    EXPECT_EQ(gpu.rows[0].start, 130'000U);
    EXPECT_EQ(gpu.rows[0].end, 150'000U);
    EXPECT_EQ(gpu.rows[0].type, reader_types::event_type_t::kernel_dispatch);
    EXPECT_EQ(from_builder.busiest_pid, 10);
}

// FK-05: the fake gzip codec told to pass through behaves like the production codec.
TEST_F(KinetoFakeFidelity, FakeGzipPassthroughEqualsProductionCodec)
{
    const auto expected = read_gz(g1());  // zlib called directly
    ASSERT_FALSE(expected.empty());

    for(const std::size_t chunk : { std::size_t{ 7 }, std::size_t{ 65'536 } })
    {
        SCOPED_TRACE("chunk " + std::to_string(chunk));
        const auto&     real = pytorch::production_gzip_codec();
        fake_gzip_codec fake{ passthrough_to(real) };

        const auto via_real = drive(pytorch::production_file_system(), real, g1(), chunk);
        const auto via_fake = drive(pytorch::production_file_system(), fake, g1(), chunk);

        EXPECT_EQ(via_real.error, "");
        EXPECT_EQ(via_fake.error, "");
        EXPECT_EQ(via_real.output, expected);
        EXPECT_EQ(via_fake.output, expected);
        EXPECT_EQ(status_text(via_fake.statuses), status_text(via_real.statuses))
            << "the fake changed an inflate status";

        const auto& stats = *fake.stats();
        EXPECT_EQ(stats.open_calls, 1U);
        EXPECT_EQ(stats.streams_created, 1U);
        EXPECT_EQ(stats.streams_destroyed, 1U);
        EXPECT_EQ(stats.inflate_calls, via_fake.statuses.size());
        EXPECT_EQ(status_text(stats.statuses), status_text(via_fake.statuses));
        EXPECT_FALSE(stats.steps_exhausted);
        EXPECT_FALSE(stats.call_limit_hit);

        // And through the whole loader: the trace made through the fake equals the one
        // made through the production codec.
        fake_gzip_codec fake_for_load{ passthrough_to(real) };
        const auto      real_trace = pytorch::load_kineto(
            g1(), {}, pytorch::production_file_system(), real, chunk);
        const auto fake_trace = pytorch::load_kineto(
            g1(), {}, pytorch::production_file_system(), fake_for_load, chunk);
        EXPECT_TRUE(real_trace.gzip);
        EXPECT_TRUE(fake_trace.gzip);
        EXPECT_EQ(real_trace.diag.x_events, 1236U);
        EXPECT_EQ(real_trace.diag.memory_events, 128U);
        EXPECT_TRUE(traces_equal(real_trace, fake_trace));
        EXPECT_EQ(fake_for_load.stats()->streams_created, 1U);
        EXPECT_EQ(fake_for_load.stats()->streams_destroyed, 1U);
    }

    // The probe has its own inflate loop (read_gzip_prefix): the fake passes through it
    // too.
    const auto&     real = pytorch::production_gzip_codec();
    fake_gzip_codec fake_for_probe{ passthrough_to(real) };
    EXPECT_TRUE(
        pytorch::kineto_prefix_matches(g1(), pytorch::production_file_system(), real));
    EXPECT_TRUE(pytorch::kineto_prefix_matches(
        g1(), pytorch::production_file_system(), fake_for_probe));
    const auto& probe_stats = *fake_for_probe.stats();
    EXPECT_EQ(probe_stats.open_calls, 1U);
    EXPECT_EQ(probe_stats.streams_created, 1U);
    EXPECT_EQ(probe_stats.streams_destroyed, 1U);
    EXPECT_GE(probe_stats.inflate_calls, 1U);
    EXPECT_EQ(probe_stats.inflate_calls, probe_stats.statuses.size());
}

// FK-11: the fake file_system serving a real file's bytes behaves like
// production_file_system().
TEST_F(KinetoFakeFidelity, FakeFileSystemEqualsProductionOnRealFile)
{
    const auto       absent = (per_test_dir() / "absent.json.gz").string();
    fake_file_system fake;
    fake.add(g1(), real_file_bytes(g1()));
    const auto& real = pytorch::production_file_system();

    EXPECT_EQ(real.open_read(absent), nullptr);
    EXPECT_EQ(fake.open_read(absent), nullptr);

    const auto file_bytes = read_binary(g1());
    ASSERT_EQ(file_bytes.size(), 40'004U) << "plan 3.2: the size of g1";

    for(const std::size_t chunk : { std::size_t{ 7 }, std::size_t{ 65'536 } })
    {
        SCOPED_TRACE("chunk " + std::to_string(chunk));
        auto real_file = real.open_read(g1());
        auto fake_file = fake.open_read(g1());
        ASSERT_NE(real_file, nullptr);
        ASSERT_NE(fake_file, nullptr);

        const auto real_run = read_all(*real_file, chunk);
        const auto fake_run = read_all(*fake_file, chunk);
        EXPECT_EQ(real_run.bytes, file_bytes);
        EXPECT_EQ(fake_run.bytes, file_bytes);
        EXPECT_EQ(fake_run.counts, real_run.counts) << "the read sizes differ";
        EXPECT_EQ(real_file->read_error(), fake_file->read_error());

        ASSERT_TRUE(real_file->rewind());
        ASSERT_TRUE(fake_file->rewind());
        const auto real_again = read_all(*real_file, chunk);
        const auto fake_again = read_all(*fake_file, chunk);
        EXPECT_EQ(real_again.bytes, file_bytes);
        EXPECT_EQ(fake_again.bytes, file_bytes);
        EXPECT_EQ(fake_again.counts, real_again.counts);
    }

    // rewind after a partial read, the way the loader's two-byte magic check uses it.
    {
        auto real_file = real.open_read(g1());
        auto fake_file = fake.open_read(g1());
        ASSERT_NE(real_file, nullptr);
        ASSERT_NE(fake_file, nullptr);
        unsigned char real_magic[2] = {};
        unsigned char fake_magic[2] = {};
        EXPECT_EQ(real_file->read(real_magic, 2), 2U);
        EXPECT_EQ(fake_file->read(fake_magic, 2), 2U);
        EXPECT_EQ(real_magic[0], 0x1f);
        EXPECT_EQ(real_magic[1], 0x8b);
        EXPECT_EQ(fake_magic[0], real_magic[0]);
        EXPECT_EQ(fake_magic[1], real_magic[1]);
        EXPECT_TRUE(real_file->rewind());
        EXPECT_TRUE(fake_file->rewind());
        const auto real_rest = read_all(*real_file, 4096);
        const auto fake_rest = read_all(*fake_file, 4096);
        EXPECT_EQ(real_rest.bytes, file_bytes);
        EXPECT_EQ(fake_rest.bytes, file_bytes);
    }

    // The probe (read_gzip_prefix) reads through the same seam: one open, one close.
    {
        fake_file_system probe_fs;
        probe_fs.add(g1(), real_file_bytes(g1()));
        const auto& codec = pytorch::production_gzip_codec();
        EXPECT_TRUE(pytorch::kineto_prefix_matches(g1(), real, codec));
        EXPECT_TRUE(pytorch::kineto_prefix_matches(g1(), probe_fs, codec));
        const auto& stats = *probe_fs.stats();
        EXPECT_EQ(stats.open_calls, 1U);
        EXPECT_EQ(stats.opens_ok, 1U);
        EXPECT_EQ(stats.closes, 1U);
        EXPECT_GT(stats.bytes_delivered, 0U);
    }
}

#endif  // PROFILER_HUB_ENABLE_PYTORCH_KINETO

}  // namespace profiler_hub::test
