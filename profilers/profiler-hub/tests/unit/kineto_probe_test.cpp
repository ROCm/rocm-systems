// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// S4: the Kineto probe on real text and real files (plan 4 S4, rows KP-01 .. KP-27 and
// the real-trace case). The probe reads a bounded prefix and answers yes or no; the
// rows run the production file system and the production gzip codec. The read and zlib
// failures are in kineto_probe_io_test.cpp.
//
// A file is a Kineto trace only if "schemaVersion" lies wholly inside the probe window
// and its value is the integer 1 (D-14; DL-007, DL-030, DL-031): KP-16, KP-17, KP-26 and
// the two HTA excerpts of the real-trace case assert the refusals.

#include "fakes/trace_builder.hpp"
#include "formats/pytorch/kineto_format.hpp"
#include "formats/pytorch/kineto_probe.hpp"
#include "formats/pytorch/kineto_production.hpp"
#include "kineto_fixture.hpp"

#include "profiler-hub/c/profiler_hub.h"
#include "profiler-hub/cpp/reader.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace profiler_hub::test
{
namespace
{
namespace fs = std::filesystem;

using pytorch::kineto_prefix_matches;
using pytorch::looks_like_kineto;
using pytorch::probe_kineto;
using pytorch::schema_version_in_prefix;
using reader_types::trace_schema_t;

constexpr std::size_t k_probe_bytes = std::size_t{ 64 } * 1024;

bool
matches(const fs::path& path)
{
    return kineto_prefix_matches(path.string(),
                                 pytorch::production_file_system(),
                                 pytorch::production_gzip_codec());
}

reader_types::file_probe_result_t
probe(const fs::path& path)
{
    return probe_kineto(path.string(),
                        pytorch::production_file_system(),
                        pytorch::production_gzip_codec());
}

// The return code of ph_ctx_create with no future; the context, if any, is freed.
ph_result_t
create_rc(const fs::path& path)
{
    ph_ctx_t          ctx = nullptr;
    const ph_result_t rc  = ph_ctx_create(&ctx, path.string().c_str(), nullptr);
    if(ctx != nullptr) ph_ctx_free(ctx);
    return rc;
}

void
expect_version(const reader_types::file_probe_result_t& result, std::uint32_t major)
{
    EXPECT_EQ(result.schema_version.major, major);
    EXPECT_EQ(result.schema_version.minor, 0u);
    EXPECT_EQ(result.schema_version.patch, 0u);
}

// F-MIN with its schemaVersion value replaced by @p value (text as it appears in JSON).
std::string
f_min_with_version(const std::string& value)
{
    std::string text = f_min_json();
    const auto  key  = std::string{ "\"schemaVersion\":1" };
    const auto  at   = text.find(key);
    EXPECT_NE(at, std::string::npos);
    text.replace(at, key.size(), "\"schemaVersion\":" + value);
    return text;
}

// Events (comma separated) of category @p category, of at least @p bytes bytes.
std::string
events_of_size(std::size_t bytes, const std::string& category = "user_annotation")
{
    const std::string event = R"({"ph":"X","cat":")" + category +
                              R"(","name":"a","pid":1,"tid":1,"ts":1,"dur":1})";
    std::string text;
    while(text.size() < bytes)
    {
        if(!text.empty()) text += ',';
        text += event;
    }
    return text;
}

}  // namespace

// KP-01
TEST(KinetoFormat, LooksLikeAccepts)
{
    EXPECT_TRUE(looks_like_kineto(R"({"traceEvents":[],"schemaVersion":1})"));
}

// KP-02
TEST(KinetoFormat, EachMarkerAlone)
{
    for(const std::string marker : { "\"schemaVersion\"",
                                     "\"deviceProperties\"",
                                     "\"distributedInfo\"",
                                     "\"baseTimeNanoseconds\"",
                                     "\"cpu_op\"" })
    {
        SCOPED_TRACE(marker);
        EXPECT_TRUE(looks_like_kineto(R"({"traceEvents":[],)" + marker + ":1}"));
    }
}

// KP-03
TEST(KinetoFormat, NeedsTraceEventsKey)
{
    EXPECT_FALSE(looks_like_kineto(R"({"schemaVersion":1,"deviceProperties":[]})"));
}

// KP-04
TEST(KinetoFormat, NeedsAMarker)
{
    EXPECT_FALSE(looks_like_kineto(R"({"traceEvents":[]})"));
}

// KP-05
TEST(KinetoFormat, FirstCharacterMustBeBrace)
{
    for(const std::string text :
        { std::string{ R"([{"traceEvents":[],"schemaVersion":1}])" },
          std::string{ R"(x{"traceEvents":[],"schemaVersion":1})" },
          std::string{},
          std::string{ "   \n\t " } })
    {
        SCOPED_TRACE(text);
        EXPECT_FALSE(looks_like_kineto(text));
    }
}

// KP-06
TEST(KinetoFormat, SkipsBomAndSpace)
{
    EXPECT_TRUE(
        looks_like_kineto("\xEF\xBB\xBF \r\n\t{\"traceEvents\":[],\"schemaVersion\":1}"));
}

// KP-07
TEST(KinetoFormat, BomOnly) { EXPECT_FALSE(looks_like_kineto("\xEF\xBB\xBF")); }

// KP-08 (O-11, DL-009; FU-001f-1). looks_like_kineto searches for the quoted keys as
// plain text. In the plan's input the keys sit inside a JSON string value, so each is
// written \"traceEvents\": the character after the word is a backslash, not the closing
// quote, and the search for "traceEvents" finds nothing. Observed on this build: false.
// The second input is the shape the search does accept without parsing: the keys are
// members of a nested object, not of the top-level one.
TEST(KinetoFormat, TextSearchIsPlain)
{
    EXPECT_FALSE(looks_like_kineto(R"({"note":"\"traceEvents\" \"cpu_op\""})"));
    EXPECT_TRUE(looks_like_kineto(R"({"note":{"traceEvents":[],"cpu_op":1}})"));
}

// KP-09
TEST(KinetoFormat, SchemaVersionDigits)
{
    EXPECT_EQ(schema_version_in_prefix(R"({"schemaVersion":1,"x":2})"), 1u);
    EXPECT_EQ(schema_version_in_prefix(R"({"schemaVersion": 2,)"), 2u);
    EXPECT_EQ(schema_version_in_prefix(R"({"a":1,"schemaVersion"  :  4 })"), 4u);
    EXPECT_EQ(schema_version_in_prefix(R"({"schemaVersion":4294967295})"), 4294967295u);
}

// KP-10
TEST(KinetoFormat, SchemaVersionCutShort)
{
    EXPECT_EQ(schema_version_in_prefix(R"({"schemaVersion":1)"), 0u);
    EXPECT_EQ(schema_version_in_prefix(R"({"schemaVersion":)"), 0u);
}

// KP-11
TEST(KinetoFormat, SchemaVersionNotAnInteger)
{
    for(const char* text : { R"("schemaVersion":1.5,)",
                             R"("schemaVersion":1e2,)",
                             R"("schemaVersion":1E2,)",
                             R"("schemaVersion":"1",)",
                             R"("schemaVersion":-1,)",
                             R"("schemaVersion":4294967296,)" })
    {
        SCOPED_TRACE(text);
        EXPECT_EQ(schema_version_in_prefix(text), 0u);
    }
}

// KP-12
TEST(KinetoFormat, SchemaVersionKeyWithoutColon)
{
    EXPECT_EQ(schema_version_in_prefix(R"(["schemaVersion"],"schemaVersion":3,)"), 3u);
    EXPECT_EQ(schema_version_in_prefix(R"("schemaVersion" 5,)"), 0u);
}

// KP-13
TEST(KinetoFormat, SchemaVersionAbsent)
{
    EXPECT_EQ(schema_version_in_prefix(R"({"traceEvents":[]})"), 0u);
    EXPECT_EQ(schema_version_in_prefix(""), 0u);
}

struct real_trace_t
{
    const char*   file;
    bool          matches;
    std::uint32_t major;       // the probe_kineto version; not read when !matches
    ph_result_t   probe_file;  // the status of probe_file
};

class KinetoProbeFile
: public KinetoFixture
, public ::testing::WithParamInterface<real_trace_t>
{};

// KP-14
TEST_F(KinetoProbeFile, PlainF_MIN)
{
    const auto path = write_text(per_test_dir(), "f_min.json", f_min_json());

    EXPECT_TRUE(matches(path));
    const auto result = probe(path);
    EXPECT_EQ(result.status, PH_RESULT_SUCCESS);
    EXPECT_EQ(result.trace_schema, trace_schema_t::pytorch_kineto);
    expect_version(result, 1u);
}

// KP-15
TEST_F(KinetoProbeFile, GzipF_MIN)
{
    const auto path = write_gz(per_test_dir(), "f_min.json.gz", f_min_json());

    EXPECT_TRUE(matches(path));
    const auto result = probe(path);
    EXPECT_EQ(result.status, PH_RESULT_SUCCESS);
    EXPECT_EQ(result.trace_schema, trace_schema_t::pytorch_kineto);
    expect_version(result, 1u);
}

// KP-16 (D-14, DL-030): a file with no schemaVersion is not a Kineto trace, whatever
// other marker it has.
TEST_F(KinetoProbeFile, NoSchemaVersion)
{
    const auto path = write_text(
        per_test_dir(),
        "no_version.json",
        R"({"traceEvents":[{"ph":"X","cat":"cpu_op","name":"a","pid":1,"tid":1,"ts":1,"dur":1}]})");

    EXPECT_FALSE(matches(path));
    EXPECT_EQ(probe_file(path.string()).status, PH_RESULT_UNSUPPORTED_FILE);
    EXPECT_EQ(create_rc(path), PH_RESULT_UNSUPPORTED_FILE);
}

// KP-17 (D-14, DL-007): only the integer 1 is a supported Kineto version; 2, 1.5 and "3"
// are refused.
TEST_F(KinetoProbeFile, SchemaVersionTwo)
{
    int index = 0;
    for(const std::string value : { "2", "1.5", "\"3\"" })
    {
        SCOPED_TRACE("schemaVersion " + value);
        const auto path = write_text(per_test_dir(),
                                     "v" + std::to_string(index++) + ".json",
                                     f_min_with_version(value));

        EXPECT_FALSE(matches(path));
        EXPECT_EQ(probe_file(path.string()).status, PH_RESULT_UNSUPPORTED_FILE);
        EXPECT_EQ(create_rc(path), PH_RESULT_UNSUPPORTED_FILE);
    }
}

// KP-18
TEST_F(KinetoProbeFile, EmptyFile)
{
    const auto path = write_text(per_test_dir(), "empty.json", "");
    ASSERT_TRUE(fs::exists(path));
    ASSERT_EQ(fs::file_size(path), 0u);

    EXPECT_FALSE(matches(path));
}

// KP-19
TEST_F(KinetoProbeFile, MissingFile)
{
    const auto path = per_test_dir() / "missing.json";
    ASSERT_FALSE(fs::exists(path));

    bool answer = true;
    EXPECT_NO_THROW(answer = matches(path));
    EXPECT_FALSE(answer);
}

// KP-20
TEST_F(KinetoProbeFile, CorruptGzip)
{
    const auto path =
        write_text(per_test_dir(),
                   "corrupt.json.gz",
                   std::string{ "\x1f\x8b\x08\x00", 4 } + std::string(40, '\xFF'));

    bool answer = true;
    EXPECT_NO_THROW(answer = matches(path));
    EXPECT_FALSE(answer);
}

// KP-21
TEST_F(KinetoProbeFile, GzipOfOtherText)
{
    const auto path = write_gz(per_test_dir(), "hello.json.gz", "hello world");

    EXPECT_FALSE(matches(path));
}

// KP-22: the probe reads a prefix and never reaches the trailer. The loader refuses the
// same file (KL-40) and ph_ctx_create then returns rc 1 (KX-09).
TEST_F(KinetoProbeFile, TruncatedGzipStillMatches)
{
    const auto whole = write_gz(per_test_dir(), "whole.json.gz", f_min_json());
    const auto bytes = read_binary(whole);
    ASSERT_GT(bytes.size(), 8u);
    const auto path =
        write_text(per_test_dir(), "m_trunc.json.gz", bytes.substr(0, bytes.size() - 8));

    EXPECT_TRUE(matches(path));
}

// KP-23 (D-4): the probe's window is the file's text across gzip members (DL-031). Member
// 1 ends at "schemaVersion":1 and member 2 is the closing brace: the digit is not the end
// of the text, so the version is 1.
TEST_F(KinetoProbeFile, GzipMembersAreOneText)
{
    const auto path = write_gz_members(per_test_dir(),
                                       "members.json.gz",
                                       { R"({"traceEvents":[],"schemaVersion":1)", "}" });

    EXPECT_TRUE(matches(path));
    expect_version(probe(path), 1u);
}

// KP-24 (D-4, case a): the window is 65536 bytes of text and the key "schemaVersion" must
// lie wholly inside it. In (a) the closing quote of the key is byte 65536 and the colon
// and the digit lie past the window: the value is read on to its end. In (b) the quote is
// byte 65537: the window holds no whole marker and the file is refused.
TEST_F(KinetoProbeFile, PrefixBoundary)
{
    const std::string head = R"({"traceEvents":[)";
    const std::string key  = R"("schemaVersion")";
    const std::string tail = ":1}";

    {
        SCOPED_TRACE("(a) the closing quote of the key is byte 65536");
        std::string text = head;
        text += std::string(k_probe_bytes - head.size() - key.size(), ' ');
        text += key;
        ASSERT_EQ(text.size(), k_probe_bytes);
        text += tail;
        const auto path = write_text(per_test_dir(), "inside.json", text);

        EXPECT_TRUE(matches(path));
        expect_version(probe(path), 1u);
        EXPECT_EQ(probe_file(path.string()).status, PH_RESULT_SUCCESS);
    }
    {
        SCOPED_TRACE("(b) the closing quote of the key is byte 65537");
        std::string text = head;
        text += std::string(k_probe_bytes - head.size() - key.size() + 1, ' ');
        text += key;
        ASSERT_EQ(text.size(), k_probe_bytes + 1);
        text += tail;
        const auto path = write_text(per_test_dir(), "outside.json", text);

        EXPECT_FALSE(matches(path));
        EXPECT_EQ(probe_file(path.string()).status, PH_RESULT_UNSUPPORTED_FILE);
    }
}

// KP-25 (D-4): a "schemaVersion":1 whose digit is the last byte of the window is read to
// its end: the "," at byte 65537 closes the run. The control puts the digit at byte
// 65535.
TEST_F(KinetoProbeFile, VersionAtBoundaryIsReadToItsEnd)
{
    const std::string head = R"({"traceEvents":["cpu_op")";
    const std::string key  = R"("schemaVersion":1)";

    for(const std::size_t digit_at : { k_probe_bytes, k_probe_bytes - 1 })
    {
        SCOPED_TRACE("the digit is byte " + std::to_string(digit_at));
        std::string text = head;
        text += std::string(digit_at - head.size() - key.size(), ' ');
        text += key;
        ASSERT_EQ(text.size(), digit_at);
        text += ",";
        const auto path =
            write_text(per_test_dir(), "v" + std::to_string(digit_at) + ".json", text);

        EXPECT_TRUE(matches(path));
        expect_version(probe(path), 1u);
    }
}

// KP-26 (D-4 case a, D-14 case b): a file whose schemaVersion starts past the first
// 64 KiB of text is refused, though the key is present later (DL-031). (a) holds
// user_annotation events, which carry no marker. (b) holds cpu_op events, a marker inside
// the window: the file is refused because the window holds no schemaVersion (DL-030).
// The control is the events of (a) with the key first.
TEST_F(KinetoProbeFile, LateSchemaVersionIsRefused)
{
    struct case_t
    {
        const char* what;
        const char* category;
        bool        late_key;
    };
    for(const case_t c :
        { case_t{ "(a) user_annotation events", "user_annotation", true },
          case_t{ "(b) cpu_op events", "cpu_op", true },
          case_t{ "control: the key first", "user_annotation", false } })
    {
        SCOPED_TRACE(c.what);
        const std::string events = events_of_size(70 * 1024, c.category);
        const std::string text =
            c.late_key ? R"({"traceEvents":[)" + events + R"(],"schemaVersion":1})"
                       : R"({"schemaVersion":1,"traceEvents":[)" + events + "]}";
        const auto key_at = text.find("\"schemaVersion\"");
        ASSERT_NE(key_at, std::string::npos);
        if(c.late_key) ASSERT_GT(key_at, k_probe_bytes);
        const auto path = write_text(per_test_dir(), "late.json", text);

        EXPECT_EQ(matches(path), !c.late_key);
        EXPECT_EQ(probe_file(path.string()).status,
                  c.late_key ? PH_RESULT_UNSUPPORTED_FILE : PH_RESULT_SUCCESS);
        EXPECT_EQ(create_rc(path),
                  c.late_key ? PH_RESULT_UNSUPPORTED_FILE : PH_RESULT_SUCCESS);
    }
}

// KP-27 (D-4): a schemaVersion inside the window but in a later gzip member is found
// (DL-031). The text is under 64 KiB, cut into two members at 40 KiB: member 1 holds no
// marker and the key ends before byte 65536 of the text.
TEST_F(KinetoProbeFile, SchemaVersionInSecondGzipMember)
{
    const std::string whole =
        R"({"traceEvents":[)" + events_of_size(58 * 1024) + R"(],"schemaVersion":1})";
    const std::size_t cut    = std::size_t{ 40 } * 1024;
    const std::string key    = R"("schemaVersion")";
    const auto        key_at = whole.find(key);
    ASSERT_GT(key_at, cut);
    ASSERT_LE(key_at + key.size(), k_probe_bytes);
    ASSERT_LT(whole.size(), k_probe_bytes);
    const std::string first  = whole.substr(0, cut);
    const std::string second = whole.substr(cut);
    ASSERT_FALSE(looks_like_kineto(first));
    const auto path = write_gz_members(per_test_dir(), "late.json.gz", { first, second });

    EXPECT_TRUE(matches(path));
    expect_version(probe(path), 1u);
    EXPECT_EQ(probe_file(path.string()).status, PH_RESULT_SUCCESS);
    EXPECT_EQ(create_rc(path), PH_RESULT_SUCCESS);
}

// The ten committed files (plan 2.1), two of them HTA excerpts with no schemaVersion
// that the probe refuses (DL-030): each through the probe on its own and through
// probe_file. The expected values are the plan's, not the probe's output.
TEST_P(KinetoProbeFile, RealTraces)
{
    const real_trace_t& expected = GetParam();
    const auto          path     = data_path(expected.file);
    ASSERT_TRUE(fs::is_regular_file(path)) << path;

    EXPECT_EQ(matches(path), expected.matches);
    const auto registry = probe_file(path.string());
    EXPECT_EQ(registry.status, expected.probe_file);
    if(!expected.matches) return;

    const auto result = probe(path);
    EXPECT_EQ(result.status, PH_RESULT_SUCCESS);
    EXPECT_EQ(result.trace_schema, trace_schema_t::pytorch_kineto);
    expect_version(result, expected.major);
    EXPECT_EQ(registry.trace_schema, trace_schema_t::pytorch_kineto);
    EXPECT_EQ(registry.schema_version.major, expected.major);
}

INSTANTIATE_TEST_SUITE_P(
    Real,
    KinetoProbeFile,
    ::testing::Values(
        real_trace_t{ "g1_linear_relu.json.gz", true, 1, PH_RESULT_SUCCESS },
        real_trace_t{ "cpu_only.json.gz", true, 1, PH_RESULT_SUCCESS },
        real_trace_t{ "event_sync.json.gz", true, 1, PH_RESULT_SUCCESS },
        real_trace_t{ "event_sync_multi_stream.json.gz", true, 1, PH_RESULT_SUCCESS },
        real_trace_t{ "backward_thread.json", false, 0, PH_RESULT_UNSUPPORTED_FILE },
        real_trace_t{ "amd_trace.json.gz", true, 1, PH_RESULT_SUCCESS },
        real_trace_t{ "triton_example.json.gz", true, 1, PH_RESULT_SUCCESS },
        real_trace_t{ "trace_compare_base.json.gz",
                      false,
                      0,
                      PH_RESULT_UNSUPPORTED_FILE },
        real_trace_t{ "simple_add_trace.json.gz", true, 1, PH_RESULT_SUCCESS },
        real_trace_t{ "simple_add_et.json.gz", false, 0, PH_RESULT_UNSUPPORTED_FILE }),
    [](const ::testing::TestParamInfo<real_trace_t>& info) {
        std::string name = info.param.file;
        for(char& c : name)
        {
            if(c == '.') c = '_';
        }
        return name;
    });

}  // namespace profiler_hub::test
