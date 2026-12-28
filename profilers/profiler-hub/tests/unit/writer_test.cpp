// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "backends/sqlite_backend_impl.hpp"
#include "profiler-hub/cpp/storage.hpp"
#include "profiler-hub/cpp/version.hpp"
#include "schema/embedded_schema.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <stdexcept>
#include <string>

namespace
{

using namespace profiler_hub;

class storage_test : public ::testing::Test
{
protected:
    void SetUp() override
    {
        const auto* test_info = ::testing::UnitTest::GetInstance()->current_test_info();
        m_db_path             = (std::filesystem::temp_directory_path() /
                     (std::string{ "storage_test_" } + test_info->name() + ".db"))
                        .string();
        std::filesystem::remove(m_db_path);
    }

    void TearDown() override { std::filesystem::remove(m_db_path); }

    std::string m_db_path;
    // Embedded verbatim into unquoted SQL table names (e.g. rocpd_string_<uuid>) by
    // insert_statements, so it must be a valid identifier fragment - no hyphens.
    std::string m_uuid = "testuuid0000";
};

TEST_F(storage_test, get_storage_version_returns_library_version)
{
    const storage_t storage{ m_db_path, m_uuid, version_t{ 3, 0, 0 } };

    const auto version = storage.get_storage_version();
    // Macros are set from the VERSION file, the same source get_storage_version() uses.
    EXPECT_EQ(version.major, PROFILER_HUB_VERSION_MAJOR);
    EXPECT_EQ(version.minor, PROFILER_HUB_VERSION_MINOR);
    EXPECT_EQ(version.patch, PROFILER_HUB_VERSION_PATCH);
}

TEST_F(storage_test, get_writer_schema_version_defaults_to_3_0_1_when_not_specified)
{
    const storage_t storage{ m_db_path, m_uuid };

    const auto version = storage.get_writer_schema_version();
    EXPECT_EQ(version.major, 3);
    EXPECT_EQ(version.minor, 0);
    EXPECT_EQ(version.patch, 1);
}

TEST_F(storage_test, get_writer_schema_version_returns_explicitly_passed_version)
{
    const storage_t storage{ m_db_path, m_uuid, version_t{ 3, 0, 0 } };

    const auto version = storage.get_writer_schema_version();
    EXPECT_EQ(version.major, 3);
    EXPECT_EQ(version.minor, 0);
    EXPECT_EQ(version.patch, 0);
}

TEST_F(storage_test, get_writer_schema_version_resolves_unspecified_to_newest_writable)
{
    const storage_t storage{ m_db_path, m_uuid, version_t{} };

    const auto version = storage.get_writer_schema_version();
    EXPECT_EQ(version.major, 3);
    EXPECT_EQ(version.minor, 0);
    EXPECT_EQ(version.patch, 1);
}

TEST_F(storage_test, construct_storage_accepts_supported_writable_schemas)
{
    for(const auto& version : k_writer_supported_versions)
    {
        SCOPED_TRACE(version.to_string());
        EXPECT_NO_THROW((storage_t{ m_db_path, m_uuid, version }));
    }
}

TEST_F(storage_test, construct_storage_rejects_schema_the_writer_cannot_write)
{
    // Every embedded schema the writer cannot populate, including ones added
    // to versions.yml after this test was written.
    for(const auto& schema : rocpd::data_storage::schema::k_embedded_schemas)
    {
        const version_t version{ schema.major, schema.minor, schema.patch };
        if(resolve_writable_schema(version) != nullptr)
        {
            continue;
        }
        SCOPED_TRACE(schema.version);
        EXPECT_THROW((storage_t{ m_db_path, m_uuid, version }), std::runtime_error);
    }
}

TEST(storage_version_test, empty_path_reports_loaded_library_version)
{
    const storage_t storage{ "", "" };
    const auto      version = storage.get_storage_version();

    EXPECT_EQ(version.major, PROFILER_HUB_VERSION_MAJOR);
    EXPECT_EQ(version.minor, PROFILER_HUB_VERSION_MINOR);
    EXPECT_EQ(version.patch, PROFILER_HUB_VERSION_PATCH);
}

}  // namespace
