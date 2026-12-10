// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Both API versions in one translation unit. The structs are written as api::v1:: and
// api::v2::. The checks are compile-time: a struct of the wrong version, or a field the
// version does not have, must not compile.

#include "profiler-hub/cpp/writer/writer_v1.hpp"
#include "profiler-hub/cpp/writer/writer_v2.hpp"

#include <gtest/gtest.h>
#include <sqlite3.h>

#include <filesystem>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace
{

namespace ph = profiler_hub;
namespace v1 = ph::api::v1;
namespace v2 = ph::api::v2;

using writer_v1 = ph::writer_t<ph::api_version::v1>;
using writer_v2 = ph::writer_t<ph::api_version::v2>;
using env_t     = ph::api::common::trace_environment_t;

template <typename W, typename S>
concept accepts_region =
    requires(W& w, const S& s, const env_t& env) { w.insert_region_data(s, env); };

template <typename W, typename S>
concept accepts_kernel_dispatch = requires(W& w, const S& s, const env_t& env) {
    w.insert_kernel_dispatch_data(s, env);
};

template <typename W, typename S>
concept accepts_memory_copy =
    requires(W& w, const S& s, const env_t& env) { w.insert_memory_copy_data(s, env); };

template <typename S>
concept has_pipe_id = requires(S s) { s.pipe_id; };

// Each writer takes the structs of its own version.
static_assert(accepts_region<writer_v1, v1::region_data_t>);
static_assert(accepts_kernel_dispatch<writer_v1, v1::kernel_dispatch_data_t>);
static_assert(accepts_memory_copy<writer_v1, v1::memory_copy_data_t>);
static_assert(accepts_region<writer_v2, v2::region_data_t>);
static_assert(accepts_kernel_dispatch<writer_v2, v2::kernel_dispatch_data_t>);
static_assert(accepts_memory_copy<writer_v2, v2::memory_copy_data_t>);

// Every record that carries an event differs between versions (API v2 has
// parent_event_id), so each version has a type of its own. The struct of the other
// version does not compile, even when both headers are included, and the two do not
// convert.
static_assert(!std::is_same_v<v1::event_data_t, v2::event_data_t>);
static_assert(!std::is_same_v<v1::region_data_t, v2::region_data_t>);
static_assert(!std::is_same_v<v1::memory_copy_data_t, v2::memory_copy_data_t>);
static_assert(!std::is_same_v<v1::kernel_dispatch_data_t, v2::kernel_dispatch_data_t>);
static_assert(!accepts_region<writer_v1, v2::region_data_t>);
static_assert(!accepts_region<writer_v2, v1::region_data_t>);
static_assert(!accepts_memory_copy<writer_v1, v2::memory_copy_data_t>);
static_assert(!accepts_memory_copy<writer_v2, v1::memory_copy_data_t>);
static_assert(!accepts_kernel_dispatch<writer_v1, v2::kernel_dispatch_data_t>);
static_assert(!accepts_kernel_dispatch<writer_v2, v1::kernel_dispatch_data_t>);
static_assert(!std::is_convertible_v<v2::region_data_t, v1::region_data_t>);
static_assert(!std::is_convertible_v<v1::region_data_t, v2::region_data_t>);

// A field the version does not have does not exist in its struct.
template <typename S>
concept has_parent_event_id = requires(S s) { s.parent_event_id; };
template <typename S>
concept has_xcc = requires(S s) { s.xcc; };
template <typename S>
concept has_location = requires(S s) { s.location; };
template <typename S>
concept has_graph_exec_id = requires(S s) { s.graph_exec_id; };

static_assert(!has_pipe_id<v1::kernel_dispatch_data_t>);
static_assert(has_pipe_id<v2::kernel_dispatch_data_t>);
static_assert(!has_parent_event_id<v1::event_data_t>);
static_assert(has_parent_event_id<v2::event_data_t>);
// Counter location: on the pmc event up to 3.0.4, on the counter identity from 3.0.5.
static_assert(has_xcc<v1::pmc_event_data_t>);
static_assert(!has_xcc<v2::pmc_event_data_t>);
static_assert(!has_location<v1::pmc_info_unique_id_t>);
static_assert(has_location<v2::pmc_info_unique_id_t>);
// Graph ids (3.0.2) are in both.
static_assert(has_graph_exec_id<v1::kernel_dispatch_data_t>);
static_assert(has_graph_exec_id<v2::kernel_dispatch_data_t>);

// Structs of the tables API v2 added in 3.1.0 (API v1 has none of them).
static_assert(sizeof(v2::blob_event_data_t) > 0);
static_assert(sizeof(v2::gpu_pc_sample_data_t) > 0);
static_assert(sizeof(v2::disassembly_data_t) > 0);

// Records that never changed are one type in every version.
static_assert(std::is_same_v<v1::node_info_t, v2::node_info_t>);
static_assert(std::is_same_v<v1::trace_environment_t, v2::trace_environment_t>);

// The tag picks the writer type.
static_assert(
    std::is_same_v<decltype(ph::writer_t{ std::string{}, std::string{}, ph::api_v1 }),
                   writer_v1>);
static_assert(
    std::is_same_v<decltype(ph::writer_t{ std::string{}, std::string{}, ph::api_v2 }),
                   writer_v2>);

// The version of a storage is part of its type, and the writer takes it from there.
using storage_v1 = ph::api_storage_t<ph::api_version::v1>;
using storage_v2 = ph::api_storage_t<ph::api_version::v2>;

static_assert(std::is_same_v<
              decltype(ph::api_storage_t{ std::string{}, std::string{}, ph::api_v1 }),
              storage_v1>);
static_assert(std::is_same_v<
              decltype(ph::api_storage_t{ std::string{}, std::string{}, ph::api_v2 }),
              storage_v2>);
static_assert(
    std::is_same_v<decltype(ph::writer_t{ std::declval<storage_v1>() }), writer_v1>);
static_assert(
    std::is_same_v<decltype(ph::writer_t{ std::declval<storage_v2>() }), writer_v2>);
static_assert(std::is_constructible_v<writer_v1, storage_v1>);
static_assert(std::is_constructible_v<writer_v2, storage_v2>);
// A storage of another version does not make the writer, and a storage is not copied.
static_assert(!std::is_constructible_v<writer_v1, storage_v2>);
static_assert(!std::is_constructible_v<writer_v2, storage_v1>);
static_assert(!std::is_copy_constructible_v<storage_v1>);
// make_writer gives the heap writer of the version of the storage.
static_assert(std::is_same_v<decltype(ph::make_writer(std::declval<storage_v1>())),
                             std::unique_ptr<writer_v1>>);
static_assert(std::is_same_v<decltype(ph::make_writer(std::declval<storage_v2>())),
                             std::unique_ptr<writer_v2>>);

// The schema the file got: 3.<minor>.<patch>, read with plain SQLite.
std::string
schema_version_in(const std::string& path, const std::string& uuid)
{
    sqlite3* db = nullptr;
    EXPECT_EQ(sqlite3_open_v2(path.c_str(), &db, SQLITE_OPEN_READONLY, nullptr),
              SQLITE_OK);

    const auto sql = "SELECT tag, value FROM rocpd_metadata_" + uuid +
                     " WHERE tag IN ('schema_version_major', 'schema_version_minor', "
                     "'schema_version_patch') ORDER BY tag";
    sqlite3_stmt* stmt = nullptr;
    EXPECT_EQ(sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr), SQLITE_OK);

    std::string parts[3];  // major, minor, patch (ORDER BY tag sorts them that way)
    for(int i = 0; i < 3 && sqlite3_step(stmt) == SQLITE_ROW; ++i)
        parts[i] = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));

    sqlite3_finalize(stmt);
    sqlite3_close(db);
    return parts[0] + "." + parts[1] + "." + parts[2];
}

TEST(api_flat_versions, a_writer_of_a_typed_storage_creates_its_schema)
{
    const auto dir = std::filesystem::temp_directory_path();
    const auto v1  = (dir / "api_flat_storage_v1.db").string();
    const auto v2  = (dir / "api_flat_storage_v2.db").string();
    std::filesystem::remove(v1);
    std::filesystem::remove(v2);

    {
        ph::api_storage_t storage{ v1, "storageuuid", ph::api_v1 };
        ph::writer_t      writer{ std::move(storage) };
        static_assert(std::is_same_v<decltype(writer), writer_v1>);
        writer.flush_in_memory_data_to_disk();
    }
    {
        ph::api_storage_t storage{ v2, "storageuuid", ph::api_v2 };
        auto              writer = ph::make_writer(std::move(storage));
        static_assert(std::is_same_v<decltype(writer), std::unique_ptr<writer_v2>>);
        writer->flush_in_memory_data_to_disk();
    }

    EXPECT_EQ(schema_version_in(v1, "storageuuid"), "3.0.4");
    EXPECT_EQ(schema_version_in(v2, "storageuuid"), "3.1.1");

    std::filesystem::remove(v1);
    std::filesystem::remove(v2);
}

TEST(api_flat_versions, each_version_maps_to_its_schema)
{
    EXPECT_EQ(ph::schema_version_of(ph::api_version::v1), (ph::version_t{ 3, 0, 4 }));
    EXPECT_EQ(ph::schema_version_of(ph::api_version::v2), (ph::version_t{ 3, 1, 1 }));
}

TEST(api_flat_versions, compile_time_rules_hold)
{
    // The checks above run at compile time. The test records that the file compiled.
    SUCCEED();
}

}  // namespace
