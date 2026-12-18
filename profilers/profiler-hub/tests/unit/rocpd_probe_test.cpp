// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "formats/rocpd/rocpd_probe.hpp"
#include "kineto_fixture.hpp"
#include "profiler-hub/cpp/reader_types.hpp"
#include "trace_fixtures.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <sqlite3.h>

#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace
{

using namespace profiler_hub;
using reader_types::file_probe_result_t;
using reader_types::trace_schema_t;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::StartsWith;
using ::testing::UnorderedElementsAre;

/** The uuid "U" of the plan rows. */
constexpr const char* U = "abc_123";

struct tag_t
{
    std::string tag;
    std::string value;
};

struct table_t
{
    std::string        name;
    std::vector<tag_t> tags;
};

void
exec_sql(sqlite3* db, const std::string& sql)
{
    char* error = nullptr;
    ASSERT_EQ(sqlite3_exec(db, sql.c_str(), nullptr, nullptr, &error), SQLITE_OK)
        << sql << ": " << (error != nullptr ? error : "");
    sqlite3_free(error);
}

/** Creates a plain SQLite file and runs @p sql on it, in order. */
void
make_sqlite_file(const std::filesystem::path& path, const std::vector<std::string>& sql)
{
    std::filesystem::remove(path);
    sqlite3* db = nullptr;
    ASSERT_EQ(sqlite3_open(path.string().c_str(), &db), SQLITE_OK);
    for(const std::string& statement : sql)
    {
        exec_sql(db, statement);
    }
    ASSERT_EQ(sqlite3_close(db), SQLITE_OK);
}

/** Every table has the columns (tag TEXT, value TEXT) and one row per tag. */
void
make_metadata_db(const std::filesystem::path& path, const std::vector<table_t>& tables)
{
    std::vector<std::string> sql;
    for(const table_t& table : tables)
    {
        sql.push_back("CREATE TABLE \"" + table.name + "\" (tag TEXT, value TEXT)");
        for(const tag_t& entry : table.tags)
        {
            sql.push_back("INSERT INTO \"" + table.name + "\" VALUES ('" + entry.tag +
                          "', '" + entry.value + "')");
        }
    }
    make_sqlite_file(path, sql);
}

void
make_rocpd_v3(const std::filesystem::path& path)
{
    test::write_thread_track_with_two_regions(path.string());
}

std::vector<tag_t>
components(const std::string& major, const std::string& minor, const std::string& patch)
{
    return { { "schema_version_major", major },
             { "schema_version_minor", minor },
             { "schema_version_patch", patch } };
}

table_t
guid_table(const std::string& uuid, std::vector<tag_t> tags)
{
    return { "rocpd_metadata_" + uuid, std::move(tags) };
}

std::string
version_of(const file_probe_result_t& result)
{
    return result.schema_version.to_string();
}

void
expect_failure(const file_probe_result_t& result,
               ph_result_t                status,
               trace_schema_t             schema,
               const std::string&         message)
{
    EXPECT_EQ(result.status, status);
    EXPECT_EQ(result.trace_schema, schema);
    EXPECT_THAT(result.message, HasSubstr(message));
}

/** Writes a database holding @p tables and probes it. */
file_probe_result_t
probe_tables(const std::filesystem::path& dir, const std::vector<table_t>& tables)
{
    const auto path = dir / "probe.db";
    make_metadata_db(path, tables);
    return profiler_hub::rocpd_probe(path.string());
}

// The probe answers from the file alone: these rows write real SQLite files.

// RP-01
TEST(RocpdProbe, MatchesMagic)
{
    const test::scoped_test_dir dir;

    const auto exact = test::write_text(dir.path(), "exact", "SQLite format 3");
    EXPECT_TRUE(rocpd_matches(exact.string())) << "the 15-byte magic";

    const auto short_magic = test::write_text(dir.path(), "short", "SQLite format ");
    EXPECT_FALSE(rocpd_matches(short_magic.string())) << "14 bytes of the magic";

    EXPECT_FALSE(rocpd_matches(dir.path().string())) << "a directory";
    EXPECT_FALSE(rocpd_matches((dir.path() / "absent").string())) << "a missing path";

    const auto empty = test::write_text(dir.path(), "empty", "");
    EXPECT_FALSE(rocpd_matches(empty.string())) << "an empty file";

    const auto database = dir.path() / "real.db";
    make_metadata_db(database, { guid_table(U, components("3", "0", "1")) });
    EXPECT_TRUE(rocpd_matches(database.string())) << "a real SQLite database";
}

// RP-02
TEST(RocpdProbe, MagicOnlyFile)
{
    const test::scoped_test_dir dir;
    const auto file = test::write_text(dir.path(), "magic", "SQLite format 3");

    const auto result = rocpd_probe(file.string());
    expect_failure(result,
                   PH_RESULT_INVALID_FILE,
                   trace_schema_t::rocpd,
                   "rocpd metadata tables could not be listed");
    EXPECT_THAT(result.message, StartsWith("rocpd metadata tables could not be listed"));
}

// RP-03: the probe has not found a schema yet, so the schema stays unknown.
TEST(RocpdProbe, MissingFile)
{
    const test::scoped_test_dir dir;

    const auto result = rocpd_probe((dir.path() / "absent.db").string());
    expect_failure(result,
                   PH_RESULT_INVALID_FILE,
                   trace_schema_t::unknown,
                   "SQLite database could not be opened read-only");
    EXPECT_THAT(result.message,
                StartsWith("SQLite database could not be opened read-only"));
}

// RP-04: the probe has not found a schema yet, so the schema stays unknown.
TEST(RocpdProbe, NoMetadataTable)
{
    const test::scoped_test_dir dir;
    const auto                  path = dir.path() / "other.db";
    make_sqlite_file(path, { "CREATE TABLE t (x INTEGER)" });

    const auto result = rocpd_probe(path.string());
    expect_failure(result,
                   PH_RESULT_UNSUPPORTED_FILE,
                   trace_schema_t::unknown,
                   "SQLite database has no rocpd_metadata table");
    EXPECT_EQ(result.message, "SQLite database has no rocpd_metadata table");
}

// RP-05
TEST(RocpdProbe, GuidTableComponents)
{
    const test::scoped_test_dir dir;

    const auto result =
        probe_tables(dir.path(), { guid_table(U, components("3", "0", "1")) });
    EXPECT_EQ(result.status, PH_RESULT_SUCCESS);
    EXPECT_EQ(result.trace_schema, trace_schema_t::rocpd);
    EXPECT_EQ(version_of(result), "3.0.1");
    EXPECT_EQ(result.uuid, U);
    EXPECT_THAT(result.uuids, ::testing::ElementsAre(U));
    EXPECT_THAT(result.message, IsEmpty());
}

// RP-06
TEST(RocpdProbe, VersionText)
{
    const std::vector<std::pair<std::string, std::string>> cases = { { "3.2.1", "3.2.1" },
                                                                     { "3.2", "3.2.0" },
                                                                     { "3", "3.0.0" } };
    for(const auto& [text, expected] : cases)
    {
        SCOPED_TRACE("schema_version = " + text);
        const test::scoped_test_dir dir;

        const auto result =
            probe_tables(dir.path(), { guid_table(U, { { "schema_version", text } }) });
        EXPECT_EQ(result.status, PH_RESULT_SUCCESS);
        EXPECT_EQ(result.trace_schema, trace_schema_t::rocpd);
        EXPECT_EQ(version_of(result), expected);
        EXPECT_EQ(result.uuid, U);
    }
}

// RP-07
TEST(RocpdProbe, ComponentsWinOverText)
{
    const test::scoped_test_dir dir;
    auto                        tags = components("3", "1", "4");
    tags.push_back({ "schema_version", "3.9.9" });

    const auto result = probe_tables(dir.path(), { guid_table(U, tags) });
    EXPECT_EQ(result.status, PH_RESULT_SUCCESS);
    EXPECT_EQ(version_of(result), "3.1.4");
}

// RP-08 (a)
TEST(RocpdProbe, PartialComponentsUseText)
{
    const test::scoped_test_dir dir;
    auto tags = std::vector<tag_t>{ { "schema_version_major", "3" },
                                    { "schema_version_minor", "0" },
                                    { "schema_version", "3.0.7" } };

    const auto result = probe_tables(dir.path(), { guid_table(U, tags) });
    EXPECT_EQ(result.status, PH_RESULT_SUCCESS);
    EXPECT_EQ(result.trace_schema, trace_schema_t::rocpd);
    EXPECT_EQ(version_of(result), "3.0.7");
}

// RP-08 (b)
TEST(RocpdProbe, PartialComponentsWithoutTextAreIncomplete)
{
    const test::scoped_test_dir dir;
    auto tags = std::vector<tag_t>{ { "schema_version_major", "3" },
                                    { "schema_version_minor", "0" } };

    const auto result = probe_tables(dir.path(), { guid_table(U, tags) });
    expect_failure(result,
                   PH_RESULT_UNSUPPORTED_FILE,
                   trace_schema_t::rocpd,
                   "rocpd schema version is incomplete");
    EXPECT_EQ(version_of(result), "0.0.0");
}

// RP-09
TEST(RocpdProbe, NonIntegerComponent)
{
    struct bad_t
    {
        std::vector<tag_t> tags;
        std::string        name;
    };
    const std::vector<bad_t> cases = {
        { components("x", "0", "1"), "schema_version_major" },
        { components("3", "1.5", "1"), "schema_version_minor" },
        { components("3", "0", "-1"), "schema_version_patch" },
    };
    for(const bad_t& bad : cases)
    {
        SCOPED_TRACE(bad.name);
        const test::scoped_test_dir dir;

        const auto result = probe_tables(dir.path(), { guid_table(U, bad.tags) });
        expect_failure(result,
                       PH_RESULT_UNSUPPORTED_FILE,
                       trace_schema_t::rocpd,
                       "rocpd schema version is not an integer: " + bad.name);
        EXPECT_EQ(version_of(result), "0.0.0");
    }
}

// RP-10
TEST(RocpdProbe, MalformedText)
{
    const test::scoped_test_dir dir;

    const auto result =
        probe_tables(dir.path(), { guid_table(U, { { "schema_version", "three" } }) });
    expect_failure(result,
                   PH_RESULT_UNSUPPORTED_FILE,
                   trace_schema_t::rocpd,
                   "rocpd schema_version text is malformed");
}

// RP-11
TEST(RocpdProbe, NoVersionTags)
{
    const test::scoped_test_dir dir;

    const auto result = probe_tables(dir.path(), { guid_table(U, { { "foo", "bar" } }) });
    expect_failure(result,
                   PH_RESULT_UNSUPPORTED_FILE,
                   trace_schema_t::rocpd,
                   "rocpd schema version is incomplete");
}

// RP-12
TEST(RocpdProbe, UnsupportedVersion)
{
    {
        SCOPED_TRACE("{4,0,0}");
        const test::scoped_test_dir dir;
        const auto                  result =
            probe_tables(dir.path(), { guid_table(U, components("4", "0", "0")) });
        expect_failure(result,
                       PH_RESULT_UNSUPPORTED_FILE,
                       trace_schema_t::rocpd,
                       "rocpd schema version is not supported");
        EXPECT_EQ(version_of(result), "4.0.0");
    }
    {
        SCOPED_TRACE("{3,0,1} for contrast");
        const test::scoped_test_dir dir;
        const auto                  result =
            probe_tables(dir.path(), { guid_table(U, components("3", "0", "1")) });
        EXPECT_EQ(result.status, PH_RESULT_SUCCESS);
        EXPECT_EQ(version_of(result), "3.0.1");
    }
}

// RP-13: with the schema 2 reader on, the GUID rule refuses the file; without it the
// version is refused first (O-13, DL-011).
TEST(RocpdProbe, GuidTableNeedsV3)
{
    const test::scoped_test_dir dir;

    const auto result =
        probe_tables(dir.path(), { guid_table(U, components("2", "0", "0")) });
#if PROFILER_HUB_ENABLE_ROCPD_V2
    expect_failure(result,
                   PH_RESULT_UNSUPPORTED_FILE,
                   trace_schema_t::rocpd,
                   "GUID-suffixed rocpd tables need schema version 3 or later");
#else
    expect_failure(result,
                   PH_RESULT_UNSUPPORTED_FILE,
                   trace_schema_t::rocpd,
                   "rocpd schema version is not supported");
#endif
    EXPECT_EQ(version_of(result), "2.0.0");
    EXPECT_EQ(result.uuid, U);
}

// RP-14
TEST(RocpdProbe, LegacyTable)
{
    const test::scoped_test_dir dir;

    const auto result =
        probe_tables(dir.path(), { { "rocpd_metadata", components("2", "0", "0") } });
#if PROFILER_HUB_ENABLE_ROCPD_V2
    EXPECT_EQ(result.status, PH_RESULT_SUCCESS);
    EXPECT_EQ(result.trace_schema, trace_schema_t::rocpd);
    EXPECT_EQ(version_of(result), "2.0.0");
    EXPECT_THAT(result.uuid, IsEmpty());
    EXPECT_THAT(result.uuids, IsEmpty());
    EXPECT_THAT(result.message, IsEmpty());
#else
    expect_failure(result,
                   PH_RESULT_UNSUPPORTED_FILE,
                   trace_schema_t::rocpd,
                   "rocpd schema version is not supported");
    EXPECT_EQ(version_of(result), "2.0.0");
#endif
}

// RP-15
TEST(RocpdProbe, LegacyTableNeedsV2)
{
    const test::scoped_test_dir dir;

    const auto result =
        probe_tables(dir.path(), { { "rocpd_metadata", components("3", "0", "1") } });
    expect_failure(result,
                   PH_RESULT_UNSUPPORTED_FILE,
                   trace_schema_t::rocpd,
                   "unsuffixed rocpd_metadata needs schema version 2");
    EXPECT_EQ(version_of(result), "3.0.1");
}

// RP-16: the table exists but has no tag and value columns, so the SELECT fails to
// prepare.
TEST(RocpdProbe, TableWithoutTagColumns)
{
    const test::scoped_test_dir dir;
    const auto                  path = dir.path() / "columns.db";
    make_sqlite_file(path,
                     { "CREATE TABLE \"rocpd_metadata_abc_123\" (a TEXT, b TEXT)",
                       "INSERT INTO \"rocpd_metadata_abc_123\" VALUES ('x', 'y')" });

    const auto result = rocpd_probe(path.string());
    expect_failure(result,
                   PH_RESULT_INVALID_FILE,
                   trace_schema_t::rocpd,
                   "rocpd schema version could not be read");
    EXPECT_THAT(result.message, StartsWith("rocpd schema version could not be read"));
    EXPECT_EQ(result.uuid, U);
}

// RP-17: the LIKE finds the name, the uuid after the prefix is empty.
TEST(RocpdProbe, MalformedTableName)
{
    const test::scoped_test_dir dir;

    const auto result =
        probe_tables(dir.path(), { { "rocpd_metadata_", components("3", "0", "1") } });
    expect_failure(result,
                   PH_RESULT_UNSUPPORTED_FILE,
                   trace_schema_t::rocpd,
                   "rocpd metadata uuid is not an identifier");
}

// RP-18
TEST(RocpdProbe, UuidNotIdentifier)
{
    const test::scoped_test_dir dir;

    const auto result =
        probe_tables(dir.path(), { { "rocpd_metadata_a-b", components("3", "0", "1") } });
    expect_failure(result,
                   PH_RESULT_UNSUPPORTED_FILE,
                   trace_schema_t::rocpd,
                   "rocpd metadata uuid is not an identifier");
}

// RP-19: the listing order is the order of the tables in the file, so the uuids are
// compared as a set; uuid is the first of them.
TEST(RocpdProbe, SeveralGuidTables)
{
    const test::scoped_test_dir dir;

    const auto result = probe_tables(dir.path(),
                                     { guid_table("u1", components("3", "0", "1")),
                                       guid_table("u2", components("3", "0", "1")) });
    EXPECT_EQ(result.status, PH_RESULT_SUCCESS);
    EXPECT_EQ(result.trace_schema, trace_schema_t::rocpd);
    EXPECT_EQ(version_of(result), "3.0.1");
    EXPECT_THAT(result.uuids, UnorderedElementsAre("u1", "u2"));
    ASSERT_FALSE(result.uuids.empty());
    EXPECT_EQ(result.uuid, result.uuids.front());
}

// RP-20: the first table written is the first listed, and it gives the version.
TEST(RocpdProbe, SeveralGuidTablesDisagree)
{
    const test::scoped_test_dir dir;

    const auto result = probe_tables(dir.path(),
                                     { guid_table("u1", components("3", "0", "1")),
                                       guid_table("u2", components("3", "0", "2")) });
    expect_failure(result,
                   PH_RESULT_UNSUPPORTED_FILE,
                   trace_schema_t::rocpd,
                   "rocpd metadata tables do not share a schema version");
    EXPECT_EQ(version_of(result), "3.0.1");
    EXPECT_EQ(result.uuid, "u1");
}

// RP-21
TEST(RocpdProbe, FirstBadTableWins)
{
    const test::scoped_test_dir dir;

    const auto result =
        probe_tables(dir.path(),
                     { guid_table("u1", components("3", "0", "1")),
                       guid_table("u2", { { "schema_version", "bad" } }) });
    expect_failure(result,
                   PH_RESULT_UNSUPPORTED_FILE,
                   trace_schema_t::rocpd,
                   "rocpd schema_version text is malformed");
}

// RP-22: the expected version is read from the file with plain sqlite3, not through
// the probe.
TEST(RocpdProbe, RealWriterFile)
{
    const test::scoped_test_dir dir;
    const auto                  path = dir.path() / "writer.db";
    make_rocpd_v3(path);

    sqlite3* db = nullptr;
    ASSERT_EQ(sqlite3_open_v2(path.string().c_str(), &db, SQLITE_OPEN_READONLY, nullptr),
              SQLITE_OK);
    const std::string table = "rocpd_metadata_" + std::string{ test::trace_uuid };
    std::string       recorded[3];
    const char*       tags[3] = { "schema_version_major",
                                  "schema_version_minor",
                                  "schema_version_patch" };
    for(int i = 0; i < 3; ++i)
    {
        const std::string sql =
            "SELECT value FROM \"" + table + "\" WHERE tag = '" + tags[i] + "'";
        sqlite3_stmt* statement = nullptr;
        ASSERT_EQ(sqlite3_prepare_v2(db, sql.c_str(), -1, &statement, nullptr), SQLITE_OK)
            << sql;
        ASSERT_EQ(sqlite3_step(statement), SQLITE_ROW) << sql;
        recorded[i] = reinterpret_cast<const char*>(sqlite3_column_text(statement, 0));
        sqlite3_finalize(statement);
    }
    sqlite3_close(db);
    ASSERT_FALSE(recorded[0].empty());

    const auto result = rocpd_probe(path.string());
    EXPECT_EQ(result.status, PH_RESULT_SUCCESS);
    EXPECT_EQ(result.trace_schema, trace_schema_t::rocpd);
    EXPECT_EQ(version_of(result), recorded[0] + "." + recorded[1] + "." + recorded[2]);
    EXPECT_EQ(result.uuid, std::string{ test::trace_uuid });
    EXPECT_THAT(result.uuids, ::testing::ElementsAre(std::string{ test::trace_uuid }));
    EXPECT_TRUE(rocpd_matches(path.string()));
}

// RP-23: SQLite LIKE ignores case, the prefix check does not.
TEST(RocpdProbe, TableNameCaseMismatch)
{
    const test::scoped_test_dir dir;

    const auto result =
        probe_tables(dir.path(), { { "ROCPD_METADATA_U", components("3", "0", "1") } });
    expect_failure(result,
                   PH_RESULT_UNSUPPORTED_FILE,
                   trace_schema_t::rocpd,
                   "rocpd metadata table name is malformed");
}

}  // namespace
