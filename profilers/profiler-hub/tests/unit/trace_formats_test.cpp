// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "kineto_fixture.hpp"
#include "trace_fixtures.hpp"

#include "format_source.hpp"
#include "formats/rocpd/rocpd_probe.hpp"
#include "formats/rocpd/rocpd_source.hpp"
#include "formats/trace_formats.hpp"
#include "profiler-hub/c/profiler_hub_types.h"
#include "profiler-hub/cpp/reader.hpp"
#include "profiler-hub/cpp/storage.hpp"
#include "reader_catalog.hpp"
#include "reader_impl.hpp"
#include "trim_schema.hpp"

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO
#    include "formats/pytorch/pytorch_source.hpp"
#endif

#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

namespace fs = std::filesystem;
using namespace profiler_hub::test;
using profiler_hub::format_entries;
using profiler_hub::format_entry_t;
using profiler_hub::is_supported_format;
using profiler_hub::make_reader_impl;
using profiler_hub::make_trim_schema;
using profiler_hub::open_format_source;
using profiler_hub::source_request_t;
using profiler_hub::trim_in_format;
using profiler_hub::version_t;
using profiler_hub::reader_types::trace_format_t;
using profiler_hub::reader_types::trace_schema_t;

constexpr trace_schema_t unknown_schema = static_cast<trace_schema_t>(99);

// A real rocpd v3 file: a writer on the default (newest) schema, one thread track.
void
make_rocpd_v3(const fs::path& path)
{
    fs::remove(path);
    auto writer = make_trace_writer(path.string());
    register_thread_track(*writer);
    writer->flush_in_memory_data_to_disk();
}

source_request_t
request_for(const std::string&                                     path,
            const profiler_hub::reader_types::file_probe_result_t& probe)
{
    return source_request_t{ path,
                             probe.uuid,
                             { probe.trace_schema, probe.schema_version } };
}

// R-01
TEST(TraceFormats, RocpdV3Supported)
{
    EXPECT_TRUE(is_supported_format({ trace_schema_t::rocpd, version_t{ 3, 0, 1 } }));
    EXPECT_TRUE(is_supported_format({ trace_schema_t::rocpd, version_t{ 3, 0, 0 } }));
    EXPECT_TRUE(is_supported_format({ trace_schema_t::rocpd, version_t{ 3, 99, 99 } }));
}

// R-02
TEST(TraceFormats, RocpdV2FollowsBuildOption)
{
    const bool v2_built = PROFILER_HUB_ENABLE_ROCPD_V2 != 0;
    EXPECT_EQ(is_supported_format({ trace_schema_t::rocpd, version_t{ 2, 0, 0 } }),
              v2_built);
    EXPECT_EQ(is_supported_format({ trace_schema_t::rocpd, version_t{ 2, 3, 1 } }),
              v2_built);
}

// R-03
TEST(TraceFormats, RocpdOtherMajorsRefused)
{
    EXPECT_FALSE(is_supported_format({ trace_schema_t::rocpd, version_t{ 0, 0, 0 } }));
    EXPECT_FALSE(is_supported_format({ trace_schema_t::rocpd, version_t{ 1, 9, 9 } }));
    EXPECT_FALSE(is_supported_format({ trace_schema_t::rocpd, version_t{ 4, 0, 0 } }));
    EXPECT_FALSE(is_supported_format({ trace_schema_t::rocpd, version_t{ 255, 0, 0 } }));
}

// R-04: the schema comparison in find_format is the only thing that refuses this one.
TEST(TraceFormats, UnknownSchemaRefused)
{
    EXPECT_FALSE(is_supported_format({ unknown_schema, version_t{ 3, 0, 1 } }));
    EXPECT_FALSE(is_supported_format({ trace_schema_t::unknown, version_t{ 3, 0, 1 } }));
}

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO

// R-05 (D-14, DL-007): the Kineto entry supports major version 1 only
TEST(KinetoTraceFormats, PytorchSupportsMajorOneOnly)
{
    EXPECT_TRUE(
        is_supported_format({ trace_schema_t::pytorch_kineto, version_t{ 1, 0, 0 } }));
    EXPECT_FALSE(
        is_supported_format({ trace_schema_t::pytorch_kineto, version_t{ 0, 0, 0 } }));
    EXPECT_FALSE(
        is_supported_format({ trace_schema_t::pytorch_kineto, version_t{ 99, 9, 9 } }));
}

#else

// R-06
TEST(TraceFormatsKinetoOff, PytorchRefused)
{
    EXPECT_FALSE(
        is_supported_format({ trace_schema_t::pytorch_kineto, version_t{ 1, 0, 0 } }));
}

#endif

// R-07
TEST(TraceFormats, EntriesHaveNameAndSchema)
{
    const std::span<const format_entry_t> entries = format_entries();
#if PROFILER_HUB_ENABLE_PYTORCH_KINETO
    ASSERT_EQ(entries.size(), 2u);
#else
    ASSERT_EQ(entries.size(), 1u);
#endif

    EXPECT_STREQ(entries[0].name, "rocpd");
    EXPECT_EQ(entries[0].schema, trace_schema_t::rocpd);
#if PROFILER_HUB_ENABLE_PYTORCH_KINETO
    EXPECT_STREQ(entries[1].name, "pytorch");
    EXPECT_EQ(entries[1].schema, trace_schema_t::pytorch_kineto);
#endif

    for(const format_entry_t& entry : entries)
    {
        EXPECT_NE(entry.supports, nullptr) << entry.name;
        EXPECT_NE(entry.matches, nullptr) << entry.name;
        EXPECT_NE(entry.probe, nullptr) << entry.name;
        EXPECT_NE(entry.open, nullptr) << entry.name;
    }
}

// R-08
TEST(TraceFormats, RocpdEntryHasAllHooks)
{
    const format_entry_t& rocpd = format_entries()[0];
    EXPECT_NE(rocpd.make_reader, nullptr);
    EXPECT_NE(rocpd.make_trim, nullptr);
    EXPECT_NE(rocpd.trim, nullptr);
}

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO

// R-09
TEST(KinetoTraceFormats, PytorchEntryHasNoReaderOrTrim)
{
    ASSERT_EQ(format_entries().size(), 2u);
    const format_entry_t& pytorch = format_entries()[1];
    EXPECT_EQ(pytorch.make_reader, nullptr);
    EXPECT_EQ(pytorch.make_trim, nullptr);
    EXPECT_EQ(pytorch.trim, nullptr);
}

// R-10
TEST(KinetoTraceFormats, TrimIsUnsupported)
{
    const scoped_test_dir dir;
    const std::string     output = (dir.path() / "trimmed.db").string();

    EXPECT_EQ(
        trim_in_format(
            trace_schema_t::pytorch_kineto, version_t{ 1, 0, 0 }, {}, output, nullptr),
        PH_RESULT_UNSUPPORTED_FILE);
    EXPECT_EQ(static_cast<int>(PH_RESULT_UNSUPPORTED_FILE), 7);
    EXPECT_FALSE(fs::exists(output));
}

#endif

// R-11
TEST(TraceFormats, TrimUnknownSchemaIsUnsupported)
{
    const scoped_test_dir dir;
    const std::string     output = (dir.path() / "trimmed.db").string();

    EXPECT_EQ(trim_in_format(unknown_schema, version_t{ 3, 0, 1 }, {}, output, nullptr),
              PH_RESULT_UNSUPPORTED_FILE);
    EXPECT_FALSE(fs::exists(output));
}

// R-12
TEST(TraceFormats, MakeReaderRefusesUnknown)
{
    EXPECT_THROW((void) make_reader_impl(
                     { unknown_schema, version_t{ 3, 0, 1 } }, nullptr, nullptr),
                 std::invalid_argument);
}

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO

// R-13
TEST(KinetoTraceFormats, MakeReaderRefusesPytorch)
{
    EXPECT_THROW(
        (void) make_reader_impl(
            { trace_schema_t::pytorch_kineto, version_t{ 1, 0, 0 } }, nullptr, nullptr),
        std::invalid_argument);
}

#endif

// R-14
TEST(TraceFormats, MakeTrimSchema)
{
    EXPECT_NE(make_trim_schema(trace_schema_t::rocpd, version_t{ 3, 0, 1 }), nullptr);
    EXPECT_EQ(make_trim_schema(unknown_schema, version_t{ 3, 0, 1 }), nullptr);
#if PROFILER_HUB_ENABLE_PYTORCH_KINETO
    EXPECT_EQ(make_trim_schema(trace_schema_t::pytorch_kineto, version_t{ 1, 0, 0 }),
              nullptr);
#endif
}

// R-15
TEST(TraceFormats, OpenRefusesUnsupportedVersion)
{
    const source_request_t request{ "unused.db",
                                    "uuid",
                                    { trace_schema_t::rocpd, version_t{ 9, 0, 0 } } };
    try
    {
        (void) open_format_source(request);
        FAIL() << "open_format_source did not throw";
    } catch(const std::invalid_argument& error)
    {
        EXPECT_NE(
            std::string{ error.what() }.find("no format reads trace schema version"),
            std::string::npos)
            << error.what();
    }
}

// R-16: the source type is the only name a source gives, so the row checks it with a
// dynamic_cast (format_source keeps its name private).
TEST(TraceFormats, OpenRocpdV3)
{
    const scoped_test_dir dir;
    const fs::path        path = dir.path() / "t.db";
    make_rocpd_v3(path);

    const auto probe = profiler_hub::rocpd_probe(path.string());
    ASSERT_EQ(probe.status, PH_RESULT_SUCCESS) << probe.message;
    ASSERT_EQ(probe.schema_version.major, 3u);

    const std::unique_ptr<profiler_hub::format_source> source =
        open_format_source(request_for(path.string(), probe));
    ASSERT_NE(source, nullptr);
    EXPECT_NE(dynamic_cast<profiler_hub::rocpd_source*>(source.get()), nullptr);
}

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO

// R-17
TEST(KinetoTraceFormats, OpenPytorch)
{
    const std::string problem = kineto_data_guard(kineto_data_dir());
    ASSERT_TRUE(problem.empty()) << problem;
    const std::string path = data_path(kineto_guard_file).string();

    const auto probe = profiler_hub::probe_file(path);
    ASSERT_EQ(probe.status, PH_RESULT_SUCCESS) << probe.message;
    ASSERT_EQ(probe.trace_schema, trace_schema_t::pytorch_kineto);

    const std::unique_ptr<profiler_hub::format_source> source =
        open_format_source(request_for(path, probe));
    ASSERT_NE(source, nullptr);
    EXPECT_NE(dynamic_cast<profiler_hub::pytorch::pytorch_source*>(source.get()),
              nullptr);
}

#endif

}  // namespace
