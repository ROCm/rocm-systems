// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Layer I tests of load_kineto's input path (S5, KLI-01 .. KLI-13, KLI-15, KLI-16; KLI-14
// is dropped and its id is not reused). The file is a fake file system, the codec a fake
// gzip codec or the production one behind a counting fake. Every row asserts the fake's
// counters, so a fault that was never delivered cannot pass.

#include "kineto_fixture.hpp"

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO

#    include "fakes/fake_gzip.hpp"
#    include "fakes/fake_input_file.hpp"
#    include "fakes/trace_builder.hpp"
#    include "formats/pytorch/kineto_loader.hpp"
#    include "formats/pytorch/kineto_production.hpp"
#    include "sql_cancel.hpp"

#    include <gtest/gtest.h>

#    include <algorithm>
#    include <cstddef>
#    include <cstdint>
#    include <exception>
#    include <functional>
#    include <optional>
#    include <stdexcept>
#    include <string>
#    include <string_view>
#    include <utility>
#    include <vector>

namespace profiler_hub::test
{
namespace
{
namespace pt = profiler_hub::pytorch;

constexpr const char* k_path = "trace.json";

struct outcome_t
{
    bool                              threw     = false;
    bool                              cancelled = false;
    bool                              runtime   = false;
    std::string                       what;
    std::optional<pt::loaded_trace_t> trace;
};

template <typename F>
outcome_t
run(F&& f)
{
    outcome_t o;
    try
    {
        o.trace = f();
    } catch(const profiler_hub::operation_cancelled& e)
    {
        o.threw     = true;
        o.cancelled = true;
        o.what      = e.what();
    } catch(const std::runtime_error& e)
    {
        o.threw   = true;
        o.runtime = true;
        o.what    = e.what();
    } catch(const std::exception& e)
    {
        o.threw = true;
        o.what  = e.what();
    }
    return o;
}

bool
starts_with(const std::string& text, std::string_view prefix)
{
    return text.compare(0, prefix.size(), prefix) == 0;
}

std::function<bool()>
never_cancelled()
{
    return [] { return false; };
}

pt::loaded_trace_t
as_gzip(pt::loaded_trace_t t)
{
    t.gzip = true;
    return t;
}

std::string
gzip_magic_then(std::size_t filler, char fill = 'x')
{
    return std::string{ '\x1f', '\x8b' } + std::string(filler, fill);
}

fake_gzip_script_t
steps_of(std::vector<fake_gzip_step_t> steps)
{
    fake_gzip_script_t script;
    script.steps = std::move(steps);
    return script;
}

// The text of n compact cpu_op events on one thread; the i-th is "op<i>" at i*10 us.
std::string
many_events(std::size_t n)
{
    std::string text = R"({"schemaVersion":1,"traceEvents":[)";
    for(std::size_t i = 0; i < n; ++i)
    {
        if(i != 0) text += ',';
        text += R"({"ph":"X","cat":"cpu_op","name":"op)" + std::to_string(i) +
                R"(","pid":10,"tid":11,"ts":)" + std::to_string(i * 10) + R"(,"dur":5})";
    }
    text += "]}";
    return text;
}

class KinetoLoaderIo : public KinetoFixture
{
protected:
    std::string gz_of(std::string_view text)
    {
        return read_binary(write_gz(per_test_dir(), "t.json.gz", text));
    }

    static pt::loaded_trace_t load(const fake_file_system& fs,
                                   const pt::gzip_codec&   codec,
                                   std::size_t             chunk     = 1U << 20,
                                   std::function<bool()>   cancelled = never_cancelled())
    {
        return pt::load_kineto(k_path, std::move(cancelled), fs, codec, chunk);
    }

    // Every file the loader opened was closed again, on every path out of it.
    static void expect_files_closed(const fake_file_system& fs)
    {
        EXPECT_EQ(fs.stats()->closes, fs.stats()->opens_ok);
    }

    // Every stream the loader asked the codec for was destroyed again.
    static void expect_streams_destroyed(const fake_gzip_codec& codec)
    {
        EXPECT_EQ(codec.stats()->streams_destroyed, codec.stats()->streams_created);
    }
};

}  // namespace

// KLI-01
TEST_F(KinetoLoaderIo, OpenFails)
{
    fake_file_system fs;
    fake_gzip_codec  codec;
    const auto       o = run([&] { return load(fs, codec); });
    ASSERT_TRUE(o.threw);
    EXPECT_TRUE(o.runtime);
    EXPECT_EQ(o.what, std::string{ "cannot open " } + k_path);

    const auto& s = *fs.stats();
    EXPECT_EQ(s.open_calls, 1U);
    EXPECT_EQ(s.opens_ok, 0U);
    EXPECT_EQ(s.read_calls, 0U);
    EXPECT_EQ(s.bytes_delivered, 0U);
    EXPECT_EQ(codec.stats()->open_calls, 0U);
}

// KLI-02
TEST_F(KinetoLoaderIo, ReadErrorSweepPlain)
{
    const std::string text = f_min_json();
    const auto        n    = text.size();
    ASSERT_GT(n, 100U);

    for(std::size_t k = 0; k <= n; ++k)
    {
        SCOPED_TRACE("k=" + std::to_string(k));
        fake_file_system fs;
        fs.add(k_path, bytes_of(text).end_after(k));
        fake_gzip_codec codec;
        const auto      o = run([&] { return load(fs, codec); });

        if(k < n)
        {
            EXPECT_TRUE(o.threw)
                << "a file cut at byte " << k << " of " << n << " loaded as a trace";
        }
        else
        {
            ASSERT_FALSE(o.threw) << o.what;
            EXPECT_TRUE(traces_equal(f_min_trace(), *o.trace));
        }
        const auto& s = *fs.stats();
        EXPECT_EQ(s.opens_ok, 1U);
        EXPECT_EQ(s.closes, 1U);
        EXPECT_EQ(s.rewind_calls, 1U);
        EXPECT_EQ(s.rewind_failures, 0U);
        EXPECT_EQ(s.bytes_delivered, std::min<std::size_t>(k, 2) + k)
            << "the 2-byte sniff and then the k bytes the file holds";
        EXPECT_EQ(codec.stats()->open_calls, 0U) << "a plain file opens no gzip stream";
    }
}

// KLI-03
TEST_F(KinetoLoaderIo, TruncatedGzipSweep)
{
    const std::string gz = gz_of(f_min_json());
    const auto        n  = gz.size();
    ASSERT_GT(n, 20U);

    for(std::size_t k = 0; k <= n; ++k)
    {
        SCOPED_TRACE("k=" + std::to_string(k) + " of " + std::to_string(n));
        fake_file_system fs;
        fs.add(k_path, bytes_of(gz).end_after(k));
        fake_gzip_codec codec{ passthrough_to(pt::production_gzip_codec()) };
        const auto      o = run([&] { return load(fs, codec); });

        if(k < n)
        {
            EXPECT_TRUE(o.threw)
                << "a gzip file cut at byte " << k << " of " << n << " loaded as a trace";
        }
        else
        {
            ASSERT_FALSE(o.threw) << o.what;
            EXPECT_TRUE(traces_equal(as_gzip(f_min_trace()), *o.trace));
        }
        EXPECT_EQ(fs.stats()->closes, 1U);
        expect_streams_destroyed(codec);
        // Two bytes are the magic: only a file holding them is read as gzip.
        EXPECT_EQ(codec.stats()->streams_created, k >= 2 ? 1U : 0U);
    }
}

// KLI-04
TEST_F(KinetoLoaderIo, InflateInitFails)
{
    fake_file_system fs;
    fs.add(k_path, bytes_of(gz_of(f_min_json())));
    fake_gzip_script_t script;
    script.open_fails = true;
    fake_gzip_codec codec{ script };

    const auto o = run([&] { return load(fs, codec); });
    ASSERT_TRUE(o.threw);
    EXPECT_TRUE(o.runtime);
    EXPECT_FALSE(o.what.empty());

    EXPECT_EQ(codec.stats()->open_calls, 1U);
    EXPECT_EQ(codec.stats()->streams_created, 0U);
    EXPECT_EQ(codec.stats()->inflate_calls, 0U);
    EXPECT_EQ(fs.stats()->opens_ok, 1U);
    expect_files_closed(fs);
}

// KLI-05
TEST_F(KinetoLoaderIo, NeedDict)
{
    {
        SCOPED_TRACE("the stream gives a message");
        fake_file_system fs;
        fs.add(k_path, bytes_of(gzip_magic_then(62)));
        auto script    = steps_of({ step_error() });
        script.message = "need dictionary";
        fake_gzip_codec codec{ script };

        const auto o = run([&] { return load(fs, codec); });
        ASSERT_TRUE(o.threw);
        EXPECT_TRUE(o.runtime);
        EXPECT_EQ(o.what, "gzip: need dictionary");
        EXPECT_GE(codec.stats()->message_calls, 1U);
        EXPECT_EQ(codec.stats()->statuses,
                  std::vector<pt::gzip_status_t>{ pt::gzip_status_t::error })
            << "the loader stopped at the first error and asked for nothing more";
        EXPECT_EQ(codec.stats()->streams_created, 1U);
        expect_streams_destroyed(codec);
        expect_files_closed(fs);
    }
    {
        SCOPED_TRACE("the stream has no message");
        fake_file_system fs;
        fs.add(k_path, bytes_of(gzip_magic_then(62)));
        fake_gzip_codec codec{ steps_of({ step_error() }) };

        const auto o = run([&] { return load(fs, codec); });
        ASSERT_TRUE(o.threw);
        EXPECT_TRUE(o.runtime);
        EXPECT_EQ(o.what, "gzip: inflate failed");
        EXPECT_GE(codec.stats()->message_calls, 1U);
        EXPECT_EQ(codec.stats()->inflate_calls, 1U);
        expect_streams_destroyed(codec);
        expect_files_closed(fs);
    }
}

// KLI-06
TEST_F(KinetoLoaderIo, MemErrorMidStream)
{
    // 100 bytes that are a valid start of a document, so the parser asks for more.
    std::string first = R"({"traceEvents":[)";
    first.resize(100, ' ');

    fake_file_system fs;
    fs.add(k_path, bytes_of(gzip_magic_then(200)));
    auto script    = steps_of({ step_ok(first, 10), step_error() });
    script.message = "out of memory";
    fake_gzip_codec codec{ script };

    const auto o = run([&] { return load(fs, codec); });
    ASSERT_TRUE(o.threw);
    EXPECT_TRUE(o.runtime);
    EXPECT_EQ(o.what, "gzip: out of memory");

    const auto& c = *codec.stats();
    EXPECT_EQ(c.bytes_produced, 100U) << "the first inflate's output was read";
    EXPECT_EQ(c.statuses,
              (std::vector<pt::gzip_status_t>{ pt::gzip_status_t::ok,
                                               pt::gzip_status_t::error }));
    EXPECT_EQ(c.streams_created, 1U);
    EXPECT_EQ(c.streams_destroyed, 1U) << "the stream is destroyed once";
    expect_files_closed(fs);
}

// KLI-07
TEST_F(KinetoLoaderIo, TrailingGarbageAfterStreamEnd)
{
    const std::string gz = gz_of(f_min_json());
    {
        SCOPED_TRACE("16 zero bytes after the member");
        fake_file_system fs;
        fs.add(k_path, bytes_of(gz + std::string(16, '\0')));
        fake_gzip_codec codec{ passthrough_to(pt::production_gzip_codec()) };

        const auto o = run([&] { return load(fs, codec); });
        ASSERT_FALSE(o.threw) << o.what;
        EXPECT_TRUE(traces_equal(as_gzip(f_min_trace()), *o.trace));
        EXPECT_EQ(codec.stats()->reset_calls, 0U) << "zero bytes do not start a member";
        expect_streams_destroyed(codec);
        expect_files_closed(fs);
    }
    {
        SCOPED_TRACE("16 bytes of text after the member");
        fake_file_system fs;
        fs.add(k_path, bytes_of(gz + "trailing garbage"));
        fake_gzip_codec codec{ passthrough_to(pt::production_gzip_codec()) };

        const auto o = run([&] { return load(fs, codec); });
        ASSERT_TRUE(o.threw);
        EXPECT_TRUE(o.runtime);
        EXPECT_TRUE(starts_with(o.what, "gzip: ")) << o.what;
        EXPECT_EQ(codec.stats()->reset_calls, 1U) << "the text was taken as a member";
        expect_streams_destroyed(codec);
        expect_files_closed(fs);
    }
}

// KLI-08
TEST_F(KinetoLoaderIo, ChunkSizeOneEqualsDefault)
{
    const std::string text = f_gpu_json();
    fake_gzip_codec   codec;

    fake_file_system whole;
    whole.add(k_path, bytes_of(text));
    const auto expected = load(whole, codec);
    ASSERT_EQ(expected.events.size(), 3U);
    EXPECT_TRUE(traces_equal(f_gpu_trace(), expected));

    fake_file_system one;
    one.add(k_path, bytes_of(text));
    const auto actual = load(one, codec, 1);
    EXPECT_TRUE(traces_equal(expected, actual));

    const auto& s = *one.stats();
    EXPECT_EQ(s.bytes_delivered, text.size() + 2) << "the whole file, after the sniff";
    EXPECT_GE(s.read_calls, text.size()) << "one byte per read";
    EXPECT_EQ(s.largest_request, 2U) << "no read was larger than the 2-byte sniff";
    EXPECT_EQ(whole.stats()->read_calls, 3U) << "sniff, one full read, end of data";
    expect_files_closed(one);
    expect_files_closed(whole);
}

// KLI-09
TEST_F(KinetoLoaderIo, ChunkSweep)
{
    constexpr std::size_t k_events = 10'000;
    const std::string     text     = many_events(k_events);
    const std::string     gz       = gz_of(text);
    ASSERT_GT(text.size(), 500'000U);
    fake_gzip_codec plain_codec;

    for(const bool gzip : { false, true })
    {
        const auto& bytes = gzip ? gz : text;
        SCOPED_TRACE(gzip ? "gz" : "plain");
        const auto& codec =
            gzip ? static_cast<const pt::gzip_codec&>(pt::production_gzip_codec())
                 : static_cast<const pt::gzip_codec&>(plain_codec);

        fake_file_system whole;
        whole.add(k_path, bytes_of(bytes));
        const auto expected = load(whole, codec);
        ASSERT_EQ(expected.events.size(), k_events);
        EXPECT_EQ(expected.gzip, gzip);
        EXPECT_EQ(expected.names[expected.events.back().name_id],
                  "op" + std::to_string(k_events - 1));

        for(const std::size_t chunk : { 2U, 3U, 7U })
        {
            SCOPED_TRACE("chunk=" + std::to_string(chunk));
            fake_file_system fs;
            fs.add(k_path, bytes_of(bytes));
            const auto actual = load(fs, codec, chunk);
            ASSERT_EQ(actual.events.size(), k_events);
            EXPECT_TRUE(traces_equal(expected, actual));

            const auto& s = *fs.stats();
            EXPECT_EQ(s.largest_request, std::max<std::size_t>(chunk, 2));
            EXPECT_EQ(s.bytes_delivered, bytes.size() + 2);
            EXPECT_GE(s.read_calls, bytes.size() / chunk)
                << "the file came in pieces of the chunk size";
            expect_files_closed(fs);
        }
    }
}

// KLI-10
TEST_F(KinetoLoaderIo, BomSplitAcrossChunks)
{
    const std::string text = std::string{ '\xEF', '\xBB', '\xBF' } + f_min_json();
    fake_file_system  fs;
    fs.add(k_path, bytes_of(text));
    fake_gzip_codec codec;

    const auto o = run([&] { return load(fs, codec, 1); });
    ASSERT_FALSE(o.threw) << o.what;
    EXPECT_TRUE(traces_equal(f_min_trace(), *o.trace));
    EXPECT_EQ(fs.stats()->bytes_delivered, text.size() + 2);
    EXPECT_GE(fs.stats()->read_calls, text.size());
    EXPECT_EQ(fs.stats()->largest_request, 2U);
    expect_files_closed(fs);
}

// KLI-11
TEST_F(KinetoLoaderIo, CancelPolledPerChunk)
{
    constexpr std::size_t k_chunk  = 64;
    constexpr std::size_t k_chunks = 100;
    const std::string     head     = R"({"traceEvents":[)";

    fake_file_system fs;
    fs.add(k_path, generated(k_chunk * k_chunks, [&](std::uint64_t i) -> unsigned char {
               return i < head.size() ? static_cast<unsigned char>(head[i]) : ' ';
           }));
    fake_gzip_codec codec;

    std::size_t polls = 0;
    const auto  o =
        run([&] { return load(fs, codec, k_chunk, [&] { return ++polls > 3; }); });
    ASSERT_TRUE(o.threw);
    EXPECT_TRUE(o.cancelled) << o.what;

    const auto& s = *fs.stats();
    EXPECT_EQ(polls, 4U) << "polled before each chunk, and the 4th poll said stop";
    EXPECT_LE(s.bytes_delivered, 4 * k_chunk) << "at most 4 chunks were read";
    EXPECT_EQ(s.bytes_delivered, 2 + 3 * k_chunk) << "the sniff and the 3 chunks polled";
    EXPECT_EQ(s.read_calls, 4U) << "no read after the cancel";
    EXPECT_EQ(s.largest_request, k_chunk);
    expect_files_closed(fs);
}

// KLI-12
TEST_F(KinetoLoaderIo, RewindFailsAfterMagicSniff)
{
    {
        SCOPED_TRACE("gzip file");
        fake_file_system fs;
        fs.add(k_path, bytes_of(gz_of(f_min_json())).failing_rewind());
        fake_gzip_codec codec{ passthrough_to(pt::production_gzip_codec()) };

        const auto o = run([&] { return load(fs, codec); });
        EXPECT_TRUE(o.threw) << "a gzip file read from byte 2 loaded as a trace";
        EXPECT_EQ(fs.stats()->rewind_calls, 1U);
        EXPECT_EQ(fs.stats()->rewind_failures, 1U);
        EXPECT_EQ(codec.stats()->streams_created, 1U);
        expect_streams_destroyed(codec);
        expect_files_closed(fs);
    }
    {
        SCOPED_TRACE("plain file");
        fake_file_system fs;
        fs.add(k_path, bytes_of(f_min_json()).failing_rewind());
        fake_gzip_codec codec;

        const auto o = run([&] { return load(fs, codec); });
        EXPECT_TRUE(o.threw) << "a plain file read from byte 2 loaded as a trace";
        EXPECT_EQ(fs.stats()->rewind_calls, 1U);
        EXPECT_EQ(fs.stats()->rewind_failures, 1U);
        expect_files_closed(fs);
    }
}

// KLI-13: red until 045 (D-11)
TEST_F(KinetoLoaderIo, FailedRewindIsReported)
{
    fake_file_system fs;
    fs.add(k_path, bytes_of(f_min_json()).failing_rewind());
    fake_gzip_codec codec;

    const auto o = run([&] { return load(fs, codec); });
    ASSERT_EQ(fs.stats()->rewind_failures, 1U) << "the fault was delivered";
    ASSERT_TRUE(o.threw);
    EXPECT_TRUE(o.runtime);
    EXPECT_FALSE(starts_with(o.what, "JSON:"))
        << "a failed rewind was reported as a parse error of the text read from byte 2: "
        << o.what;
    expect_files_closed(fs);
}

// KLI-15: red until 045 (D-12)
TEST_F(KinetoLoaderIo, ResetFailsAtSecondMember)
{
    fake_file_system fs;
    fs.add(k_path, bytes_of(gzip_magic_then(30)));
    // Member 1 ends after 10 bytes of the file and holds a whole document; 22 more bytes
    // follow it, which the loader takes as a second member.
    auto script     = steps_of({ step_end(f_min_json(), 10), step_end("") });
    script.reset_ok = false;
    fake_gzip_codec codec{ script };

    const auto o = run([&] { return load(fs, codec); });
    ASSERT_EQ(codec.stats()->reset_calls, 1U) << "the fault was delivered";
    EXPECT_EQ(codec.stats()->streams_created, 1U);
    EXPECT_EQ(codec.stats()->streams_destroyed, 1U) << "the stream is destroyed once";
    EXPECT_TRUE(o.threw) << "a failed reset of the stream did not fail the load";
    if(o.threw)
    {
        EXPECT_TRUE(o.runtime) << o.what;
    }
    expect_files_closed(fs);
}

// KLI-16: red until 045 (D-12)
TEST_F(KinetoLoaderIo, ReadErrorIsReported)
{
    const std::string text = f_min_json();
    for(const std::size_t k : { std::size_t{ 5 }, text.size() / 2, text.size() - 1 })
    {
        SCOPED_TRACE("k=" + std::to_string(k));
        fake_file_system fs;
        fs.add(k_path, bytes_of(text).fails_at(k));
        fake_gzip_codec codec;

        const auto o = run([&] { return load(fs, codec); });
        EXPECT_EQ(fs.stats()->bytes_delivered, k + 2)
            << "the sniff and the k bytes before the failure: the fault was delivered";
        ASSERT_TRUE(o.threw);
        EXPECT_TRUE(o.runtime);
        EXPECT_FALSE(starts_with(o.what, "JSON:"))
            << "a read error was reported as a parse error, as if the file had ended: "
            << o.what;
        expect_files_closed(fs);
    }
}

}  // namespace profiler_hub::test

#endif  // PROFILER_HUB_ENABLE_PYTORCH_KINETO
