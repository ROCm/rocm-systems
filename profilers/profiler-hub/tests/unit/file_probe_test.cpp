// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "kineto_fixture.hpp"
#include "trace_fixtures.hpp"

#include "profiler-hub/c/profiler_hub.h"
#include "profiler-hub/cpp/reader.hpp"

#include <gtest/gtest.h>
#include <sqlite3.h>

#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace
{

namespace fs = std::filesystem;
using namespace profiler_hub::test;
using profiler_hub::probe_file;
using profiler_hub::reader_types::trace_schema_t;

void
make_rocpd_v3(const fs::path& path)
{
    fs::remove(path);
    auto writer = make_trace_writer(path.string());
    register_thread_track(*writer);
    writer->flush_in_memory_data_to_disk();
}

// A SQLite file with a table that is not a rocpd table.
void
make_plain_sqlite(const fs::path& path)
{
    fs::remove(path);
    sqlite3* db = nullptr;
    ASSERT_EQ(sqlite3_open(path.string().c_str(), &db), SQLITE_OK);
    ASSERT_EQ(
        sqlite3_exec(db, "CREATE TABLE unrelated(x INTEGER);", nullptr, nullptr, nullptr),
        SQLITE_OK);
    ASSERT_EQ(sqlite3_close(db), SQLITE_OK);
}

// The GUID the writer put in its table names, read back from the file itself.
std::string
guid_in_file(const fs::path& path)
{
    sqlite3* db = nullptr;
    EXPECT_EQ(sqlite3_open_v2(path.string().c_str(), &db, SQLITE_OPEN_READONLY, nullptr),
              SQLITE_OK);
    std::string       guid;
    sqlite3_stmt*     stmt   = nullptr;
    const char*       sql    = "SELECT name FROM sqlite_master WHERE type='table' AND "
                               "name LIKE 'rocpd_metadata_%'";
    const std::string prefix = "rocpd_metadata_";
    if(sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) == SQLITE_OK &&
       sqlite3_step(stmt) == SQLITE_ROW)
    {
        guid = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
        guid = guid.substr(prefix.size());
    }
    sqlite3_finalize(stmt);
    sqlite3_close(db);
    return guid;
}

// FP-01
TEST(FileProbe, EmptyPath)
{
    const auto result = probe_file("");
    EXPECT_EQ(result.status, PH_RESULT_INVALID_FILE);
    EXPECT_EQ(static_cast<int>(result.status), 8);
    EXPECT_EQ(result.message, "trace file does not exist");
}

// FP-02
TEST(FileProbe, MissingFile)
{
    const scoped_test_dir dir;
    const auto            result = probe_file((dir.path() / "nope.db").string());
    EXPECT_EQ(result.status, PH_RESULT_INVALID_FILE);
    EXPECT_EQ(result.message, "trace file does not exist");
}

// FP-03
TEST(FileProbe, Directory)
{
    const scoped_test_dir dir;
    const auto            result = probe_file(dir.path().string());
    EXPECT_EQ(result.status, PH_RESULT_UNSUPPORTED_FILE);
    EXPECT_EQ(static_cast<int>(result.status), 7);
    EXPECT_EQ(result.message, "trace path is not a file");
}

// FP-04
TEST(FileProbe, ZeroByteFile)
{
    const scoped_test_dir dir;
    const auto            path = write_text(dir.path(), "empty.bin", "");
    ASSERT_EQ(fs::file_size(path), 0u);

    const auto result = probe_file(path.string());
    EXPECT_EQ(result.status, PH_RESULT_UNSUPPORTED_FILE);
    EXPECT_EQ(result.message, "trace file is not a supported format");
}

// FP-05
TEST(FileProbe, TextFile)
{
    const scoped_test_dir dir;
    const auto            path = write_text(dir.path(), "hello.txt", "hello\n");

    const auto result = probe_file(path.string());
    EXPECT_EQ(result.status, PH_RESULT_UNSUPPORTED_FILE);
    EXPECT_EQ(result.message, "trace file is not a supported format");
}

// FP-06
TEST(FileProbe, RocpdV3)
{
    const scoped_test_dir dir;
    const fs::path        path = dir.path() / "t.db";
    make_rocpd_v3(path);

    const std::string guid = guid_in_file(path);
    ASSERT_EQ(guid, std::string{ trace_uuid });

    const auto result = probe_file(path.string());
    EXPECT_EQ(result.status, PH_RESULT_SUCCESS) << result.message;
    EXPECT_EQ(result.trace_schema, trace_schema_t::rocpd);
    EXPECT_EQ(result.schema_version.major, 3u);
    EXPECT_EQ(result.uuid, guid);
    EXPECT_EQ(result.uuids, std::vector<std::string>{ guid });
}

// FP-07
TEST(FileProbe, NonRocpdSqlite)
{
    const scoped_test_dir dir;
    const fs::path        path = dir.path() / "plain.db";
    make_plain_sqlite(path);

    const auto result = probe_file(path.string());
    EXPECT_EQ(result.status, PH_RESULT_UNSUPPORTED_FILE);
    EXPECT_EQ(result.message, "SQLite database has no rocpd_metadata table");
}

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO

// FP-08
TEST(KinetoFileProbe, F_MIN)
{
    const scoped_test_dir dir;
    const auto            path = write_text(
        dir.path(),
        "f_min.json",
        R"({"schemaVersion":1,"traceEvents":[{"ph":"X","cat":"cpu_op","name":"aten::add","pid":10,"tid":11,"ts":100.0,"dur":5.0}]})");

    const auto result = probe_file(path.string());
    EXPECT_EQ(result.status, PH_RESULT_SUCCESS) << result.message;
    EXPECT_EQ(result.trace_schema, trace_schema_t::pytorch_kineto);
    EXPECT_EQ(result.schema_version.major, 1u);
    EXPECT_EQ(result.schema_version.minor, 0u);
    EXPECT_EQ(result.schema_version.patch, 0u);
}

#endif

// FP-09
TEST(FileProbeC, NullArguments)
{
    const scoped_test_dir dir;
    const fs::path        path = dir.path() / "t.db";
    make_rocpd_v3(path);

    // ph_probe_file returns before it clears *probe, so out stays as it was.
    ph_file_probe_t out;
    std::memset(&out, 0xFF, sizeof(out));
    EXPECT_EQ(ph_probe_file(nullptr, &out), PH_RESULT_INVALID_ARGUMENT);
    ph_file_probe_t expected;
    std::memset(&expected, 0xFF, sizeof(expected));
    EXPECT_EQ(std::memcmp(&out, &expected, sizeof(out)), 0);

    EXPECT_EQ(ph_probe_file(path.string().c_str(), nullptr), PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(static_cast<int>(PH_RESULT_INVALID_ARGUMENT), 3);
}

// FP-10: the C result carries no message or status field; the code is the return value.
TEST(FileProbeC, MissingFileStatus)
{
    const scoped_test_dir dir;
    const std::string     path = (dir.path() / "nope.db").string();

    ph_file_probe_t out;
    std::memset(&out, 0xFF, sizeof(out));
    EXPECT_EQ(ph_probe_file(path.c_str(), &out), PH_RESULT_INVALID_FILE);
    EXPECT_EQ(static_cast<int>(PH_RESULT_INVALID_FILE), 8);
    EXPECT_EQ(out.trace_schema, PH_TRACE_SCHEMA_UNKNOWN);
    EXPECT_EQ(out.schema_version.major, 0u);
    EXPECT_EQ(out.schema_version.minor, 0u);
    EXPECT_EQ(out.schema_version.patch, 0u);

    EXPECT_EQ(probe_file(path).message, "trace file does not exist");
}

// FP-11: no uuid in the C struct; the GUID is FP-06's.
TEST(FileProbeC, RocpdFields)
{
    const scoped_test_dir dir;
    const fs::path        path = dir.path() / "t.db";
    make_rocpd_v3(path);

    ph_file_probe_t out{};
    EXPECT_EQ(ph_probe_file(path.string().c_str(), &out), PH_RESULT_SUCCESS);
    EXPECT_EQ(out.trace_schema, PH_TRACE_SCHEMA_ROCPD);
    EXPECT_EQ(out.schema_version.major, 3u);

    const auto cpp = probe_file(path.string());
    EXPECT_EQ(out.schema_version.minor, cpp.schema_version.minor);
    EXPECT_EQ(out.schema_version.patch, cpp.schema_version.patch);
}

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO

// FP-12
TEST(KinetoFileProbeC, G1)
{
    const std::string problem = kineto_data_guard(kineto_data_dir());
    ASSERT_TRUE(problem.empty()) << problem;
    const std::string path = data_path(kineto_guard_file).string();

    ph_file_probe_t out{};
    EXPECT_EQ(ph_probe_file(path.c_str(), &out), PH_RESULT_SUCCESS);
    EXPECT_EQ(out.trace_schema, PH_TRACE_SCHEMA_PYTORCH_KINETO);
    EXPECT_EQ(static_cast<int>(out.trace_schema), 2);
    EXPECT_EQ(out.schema_version.major, 1u);
    EXPECT_EQ(out.schema_version.minor, 0u);
    EXPECT_EQ(out.schema_version.patch, 0u);

    EXPECT_TRUE(probe_file(path).uuid.empty());
}

#endif

}  // namespace
