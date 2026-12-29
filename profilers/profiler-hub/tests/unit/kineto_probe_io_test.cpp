// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// S4: the Kineto probe through a fake file system and a fake gzip codec (plan 4.A.6, rows
// KPI-01 .. KPI-13). The probe reads a bounded prefix and answers yes or no; an I/O
// failure is "no" and is never a crash, a hang or an unbounded read. Every row asserts
// the fakes' counters as well as the answer.
//
// KPI-11 (D-18) and KPI-13 (D-12) are defect rows: they assert the correct behaviour and
// stay red until task 045 (DL-020, no skip).

#include "fakes/fake_gzip.hpp"
#include "fakes/fake_input_file.hpp"
#include "fakes/trace_builder.hpp"
#include "formats/pytorch/kineto_format.hpp"
#include "formats/pytorch/kineto_probe.hpp"
#include "formats/pytorch/kineto_production.hpp"

#include "profiler-hub/c/profiler_hub_types.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace profiler_hub::test
{
namespace
{
using pytorch::gzip_status_t;
using pytorch::kineto_prefix_matches;
using pytorch::looks_like_kineto;
using pytorch::probe_kineto;

constexpr std::size_t k_probe_bytes = std::size_t{ 64 } * 1024;
constexpr std::size_t k_magic_bytes = 2;
const std::string     k_path        = "trace.json";

// The first bytes of a gzip file: the 1F 8B magic the probe sniffs, then a plausible
// header. The fake codec never looks at them.
std::string
gzip_head()
{
    return std::string{ "\x1f\x8b\x08\x00", 4 } + std::string(16, '\0');
}

fake_file_script_t
gzip_file()
{
    return bytes_of(gzip_head());
}

bool
matches(const fake_file_system& file_system, const fake_gzip_codec& codec)
{
    return kineto_prefix_matches(k_path, file_system, codec);
}

// A codec with no scripted behaviour: any test that reaches it by mistake sees buf_error.
fake_gzip_codec
idle_codec()
{
    return fake_gzip_codec{};
}

}  // namespace

// KPI-01: the path does not open. kineto_prefix_matches is false and the fake counted one
// open that returned no file. probe_kineto on the same path gives no version; its status
// is KPI-11's (D-18), so it is not pinned here.
TEST(KinetoProbeIo, OpenFails)
{
    fake_file_system file_system;
    auto             codec = idle_codec();

    EXPECT_FALSE(matches(file_system, codec));

    const auto result = probe_kineto(k_path, file_system, codec);
    EXPECT_EQ(result.schema_version.major, 0u);

    const auto& stats = *file_system.stats();
    EXPECT_EQ(stats.open_calls, 2u);
    EXPECT_EQ(stats.opens_ok, 0u);
    EXPECT_EQ(stats.opens_by_path.at(k_path), 2u);
    EXPECT_EQ(stats.closes, 0u);
    EXPECT_EQ(stats.read_calls, 0u);
    EXPECT_EQ(codec.stats()->open_calls, 0u);
}

// KPI-02: the first read returns 0 with no error flag: an empty file is not Kineto.
TEST(KinetoProbeIo, ReadErrorAtByteZero)
{
    fake_file_system file_system;
    file_system.add(k_path, bytes_of(f_min_json()).end_after(0));
    auto codec = idle_codec();

    EXPECT_FALSE(matches(file_system, codec));

    const auto& stats = *file_system.stats();
    EXPECT_EQ(stats.opens_ok, 1u);
    EXPECT_EQ(stats.closes, 1u);
    EXPECT_EQ(stats.bytes_delivered, 0u);
    EXPECT_EQ(stats.rewind_calls, 1u);
    EXPECT_EQ(stats.rewind_failures, 0u);
    EXPECT_EQ(codec.stats()->open_calls, 0u);
}

// KPI-03: the data stops in the middle of the traceEvents key.
TEST(KinetoProbeIo, MarkerTruncatedMidKey)
{
    const std::string text = R"({"traceEv)";
    fake_file_system  file_system;
    file_system.add(k_path, bytes_of(text));
    auto codec = idle_codec();

    EXPECT_FALSE(matches(file_system, codec));

    const auto& stats = *file_system.stats();
    EXPECT_EQ(stats.bytes_delivered, k_magic_bytes + text.size());
    EXPECT_EQ(stats.opens_ok, 1u);
    EXPECT_EQ(stats.closes, 1u);
    EXPECT_EQ(codec.stats()->open_calls, 0u);
}

// KPI-04: the codec cannot open a stream. No stream was created, so none is destroyed.
TEST(KinetoProbeIo, InflateInitFails)
{
    fake_file_system file_system;
    file_system.add(k_path, gzip_file());
    fake_gzip_script_t script;
    script.open_fails = true;
    fake_gzip_codec codec{ script };

    EXPECT_FALSE(matches(file_system, codec));

    const auto& gzip = *codec.stats();
    EXPECT_EQ(gzip.open_calls, 1u);
    EXPECT_EQ(gzip.streams_created, 0u);
    EXPECT_EQ(gzip.streams_destroyed, 0u);
    EXPECT_EQ(gzip.inflate_calls, 0u);
    EXPECT_EQ(file_system.stats()->opens_ok, file_system.stats()->closes);
}

// KPI-05: the first inflate returns error.
TEST(KinetoProbeIo, DataErrorOnFirstInflate)
{
    fake_file_system file_system;
    file_system.add(k_path, gzip_file());
    fake_gzip_script_t script;
    script.steps = { step_error() };
    fake_gzip_codec codec{ script };

    EXPECT_FALSE(matches(file_system, codec));

    const auto& gzip = *codec.stats();
    EXPECT_EQ(gzip.inflate_calls, 1u);
    EXPECT_EQ(gzip.statuses, std::vector<gzip_status_t>{ gzip_status_t::error });
    EXPECT_EQ(gzip.streams_created, 1u);
    EXPECT_EQ(gzip.streams_destroyed, 1u);
    EXPECT_EQ(gzip.bytes_produced, 0u);
}

// KPI-06: buf_error with no progress ends the read; the probe does not retry for ever.
// The fake would cut a loop off at 1000 calls (call_limit_hit); the probe stops at once.
TEST(KinetoProbeIo, BufErrorNoProgressTerminates)
{
    fake_file_system file_system;
    file_system.add(k_path, gzip_file());
    fake_gzip_script_t script;
    script.steps            = { step_buf_error() };
    script.repeat_last_step = true;
    fake_gzip_codec codec{ script };

    EXPECT_FALSE(matches(file_system, codec));

    const auto& gzip = *codec.stats();
    EXPECT_GE(gzip.inflate_calls, 1u);
    EXPECT_LE(gzip.inflate_calls, 4u);
    EXPECT_FALSE(gzip.call_limit_hit);
    EXPECT_FALSE(gzip.steps_exhausted);
    EXPECT_EQ(gzip.bytes_consumed, 0u);
    EXPECT_EQ(gzip.bytes_produced, 0u);
    EXPECT_EQ(gzip.streams_created, gzip.streams_destroyed);
}

// KPI-07: the gzip stream ends with no output.
TEST(KinetoProbeIo, StreamEndBeforeAnyOutput)
{
    fake_file_system file_system;
    file_system.add(k_path, gzip_file());
    fake_gzip_script_t script;
    script.steps = { step_end("") };
    fake_gzip_codec codec{ script };

    EXPECT_FALSE(matches(file_system, codec));

    const auto& gzip = *codec.stats();
    EXPECT_EQ(gzip.inflate_calls, 1u);
    EXPECT_EQ(gzip.statuses, std::vector<gzip_status_t>{ gzip_status_t::stream_end });
    EXPECT_EQ(gzip.bytes_produced, 0u);
    EXPECT_EQ(gzip.streams_created, 1u);
    EXPECT_EQ(gzip.streams_destroyed, 1u);
}

// KPI-08: the Kineto prefix is already inflated when the error comes. The first step
// consumes one input byte only, so the probe offers the rest again and the second inflate
// call is the one that fails. The plan derived "true" (the answer depends on what was
// read); the probe answers false, because read_gzip_prefix returns false after any
// inflate status but ok and stream_end. Adam, in this task's session: assert the code's
// answer (an inflate error rejects the file even after a matching prefix).
TEST(KinetoProbeIo, OutputThenDataError)
{
    const std::string prefix = f_min_json();
    fake_file_system  file_system;
    file_system.add(k_path, gzip_file());
    fake_gzip_script_t script;
    script.steps = { step_ok(prefix, 1), step_error() };
    fake_gzip_codec codec{ script };

    EXPECT_TRUE(looks_like_kineto(prefix));
    EXPECT_FALSE(matches(file_system, codec));

    const auto& gzip = *codec.stats();
    EXPECT_EQ(gzip.inflate_calls, 2u);
    EXPECT_EQ(gzip.statuses,
              (std::vector<gzip_status_t>{ gzip_status_t::ok, gzip_status_t::error }));
    EXPECT_EQ(gzip.bytes_produced, prefix.size());
    EXPECT_EQ(gzip.streams_created, 1u);
    EXPECT_EQ(gzip.streams_destroyed, 1u);
}

// KPI-09: every stream the probe opens is destroyed once, on every path: the scripts of
// KPI-05 to KPI-08 and a success.
TEST(KinetoProbeIo, StreamDestroyedExactlyOncePerOpen)
{
    struct script_t
    {
        const char*                   what;
        std::vector<fake_gzip_step_t> steps;
        bool                          answer;
    };
    const std::vector<script_t> scripts = {
        { "data error", { step_error() }, false },
        { "buf error", { step_buf_error() }, false },
        { "end with no output", { step_end("") }, false },
        { "output then error", { step_ok(f_min_json(), 1), step_error() }, false },
        { "success", { step_end(f_min_json()) }, true },
    };

    for(const auto& s : scripts)
    {
        SCOPED_TRACE(s.what);
        fake_file_system file_system;
        file_system.add(k_path, gzip_file());
        fake_gzip_script_t script;
        script.steps = s.steps;
        fake_gzip_codec codec{ script };

        EXPECT_EQ(matches(file_system, codec), s.answer);

        EXPECT_EQ(codec.stats()->streams_created, 1u);
        EXPECT_EQ(codec.stats()->streams_destroyed, 1u);
        EXPECT_EQ(file_system.stats()->opens_ok, 1u);
        EXPECT_EQ(file_system.stats()->closes, 1u);
    }
}

// KPI-10: a 10 MiB file with no marker, made on demand. The probe asks for at most 64 KiB
// at a time and takes 64 KiB of text plus the 2 magic bytes it sniffs first, so what the
// file delivered is at most 65538 bytes; the plan's 65536 leaves the sniff out.
TEST(KinetoProbeIo, BoundedRead)
{
    fake_file_system file_system;
    file_system.add(k_path,
                    generated(std::uint64_t{ 10 } * 1024 * 1024,
                              [](std::uint64_t offset) -> unsigned char {
                                  return offset == 0 ? '{' : ' ';
                              }));
    auto codec = idle_codec();

    EXPECT_FALSE(matches(file_system, codec));

    const auto& stats = *file_system.stats();
    EXPECT_LE(stats.bytes_delivered, k_probe_bytes + k_magic_bytes);
    EXPECT_LE(stats.largest_request, k_probe_bytes);
    EXPECT_EQ(stats.opens_ok, 1u);
    EXPECT_EQ(stats.closes, 1u);
}

// KPI-11 (D-18): probe_kineto opens the file a second time, and that open fails.
// kineto_prefix_matches opened it once, so the first call matches. The probe reports
// PH_RESULT_INVALID_FILE (8), the code a missing file gets. Red until 045: today
// SUCCESS with major 0.
TEST(KinetoProbeIo, SecondOpenFailsInProbe)
{
    fake_file_system file_system;
    file_system.add(k_path, bytes_of(f_min_json()).opens_once());
    auto codec = idle_codec();

    EXPECT_TRUE(matches(file_system, codec));
    EXPECT_EQ(file_system.stats()->opens_ok, 1u);

    const auto result = probe_kineto(k_path, file_system, codec);
    EXPECT_EQ(result.status, PH_RESULT_INVALID_FILE);

    const auto& stats = *file_system.stats();
    EXPECT_EQ(stats.open_calls, 2u);
    EXPECT_EQ(stats.opens_by_path.at(k_path), 2u);
    EXPECT_EQ(stats.opens_ok, 1u);
    EXPECT_EQ(stats.closes, 1u);
}

// KPI-12: the probe's checked rewind fails after the 2-byte gzip sniff.
TEST(KinetoProbeIo, RewindFailsAfterMagicSniff)
{
    {
        SCOPED_TRACE("kineto_prefix_matches");
        fake_file_system file_system;
        file_system.add(k_path, bytes_of(f_min_json()).failing_rewind());
        auto codec = idle_codec();

        EXPECT_FALSE(matches(file_system, codec));

        const auto& stats = *file_system.stats();
        EXPECT_EQ(stats.rewind_calls, 1u);
        EXPECT_EQ(stats.rewind_failures, 1u);
        EXPECT_EQ(stats.read_calls, 1u);
        EXPECT_EQ(stats.largest_request, k_magic_bytes);
        EXPECT_EQ(stats.bytes_delivered, k_magic_bytes);
        EXPECT_EQ(stats.closes, 1u);
    }
    {
        SCOPED_TRACE("probe_kineto");
        fake_file_system file_system;
        file_system.add(k_path, bytes_of(f_min_json()).failing_rewind());
        auto codec = idle_codec();

        const auto result = probe_kineto(k_path, file_system, codec);
        EXPECT_EQ(result.schema_version.major, 0u);

        const auto& stats = *file_system.stats();
        EXPECT_EQ(stats.rewind_calls, 1u);
        EXPECT_EQ(stats.rewind_failures, 1u);
        EXPECT_EQ(stats.bytes_delivered, k_magic_bytes);
        EXPECT_EQ(stats.closes, 1u);
    }
}

// KPI-13 (D-12): a read that fails with the error flag set is reported as an error, not
// as the end of the data: probe_kineto returns a status that is neither SUCCESS nor
// PH_RESULT_UNSUPPORTED_FILE ("not Kineto"). Red until 045: the probe ignores the flag.
TEST(KinetoProbeIo, ReadErrorIsReported)
{
    fake_file_system file_system;
    file_system.add(k_path, bytes_of(f_min_json()).fails_at(0));
    auto codec = idle_codec();

    const auto result = probe_kineto(k_path, file_system, codec);
    EXPECT_NE(result.status, PH_RESULT_SUCCESS);
    EXPECT_NE(result.status, PH_RESULT_UNSUPPORTED_FILE);

    const auto& stats = *file_system.stats();
    EXPECT_EQ(stats.opens_ok, 1u);
    EXPECT_EQ(stats.bytes_delivered, 0u);
    EXPECT_GE(stats.read_calls, 1u);
    EXPECT_EQ(stats.closes, 1u);
}

}  // namespace profiler_hub::test
