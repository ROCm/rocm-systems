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

// A writer is made from a storage pointer. A pointer gives the writer of API v1, and
// naming the type gives the writer of API v2.
using storage_pointer = std::unique_ptr<ph::storage_t>;

static_assert(std::is_same_v<decltype(ph::writer_t{ std::declval<storage_pointer>() }),
                             writer_v1>);
static_assert(std::is_constructible_v<writer_v1, storage_pointer>);
static_assert(std::is_constructible_v<writer_v2, storage_pointer>);
// The path and the uuid do not make a writer.
static_assert(!std::is_constructible_v<writer_v1, std::string, std::string>);
static_assert(!std::is_constructible_v<writer_v2, std::string, std::string>);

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

TEST(api_flat_versions, a_writer_of_a_storage_pointer_creates_its_schema)
{
    const auto dir  = std::filesystem::temp_directory_path();
    const auto v1   = (dir / "api_flat_pointer_v1.db").string();
    const auto v2   = (dir / "api_flat_pointer_v2.db").string();
    const auto bad1 = (dir / "api_flat_pointer_bad1.db").string();
    const auto bad2 = (dir / "api_flat_pointer_bad2.db").string();
    for(const auto& path : { v1, v2, bad1, bad2 })
        std::filesystem::remove(path);

    {
        auto storage =
            std::make_unique<ph::storage_t>(v1, "pointeruuid", ph::api_version::v1);
        ph::writer_t writer{ std::move(storage) };
        static_assert(std::is_same_v<decltype(writer), writer_v1>);
        writer.flush_in_memory_data_to_disk();
    }
    {
        auto storage =
            std::make_unique<ph::storage_t>(v2, "pointeruuid", ph::api_version::v2);
        ph::writer_t<ph::api_version::v2> writer{ std::move(storage) };
        writer.flush_in_memory_data_to_disk();
    }

    EXPECT_EQ(schema_version_in(v1, "pointeruuid"), "3.0.4");
    EXPECT_EQ(schema_version_in(v2, "pointeruuid"), "3.1.1");

    // A storage that was created for another version fails when the writer is made.
    EXPECT_THROW(
        ph::writer_t{ std::make_unique<ph::storage_t>(bad1, "pointeruuid", ph::api_version::v2) },
        std::invalid_argument);
    EXPECT_THROW(ph::writer_t<ph::api_version::v2>{ std::make_unique<ph::storage_t>(
                     bad2, "pointeruuid", ph::api_version::v1) },
                 std::invalid_argument);

    for(const auto& path : { v1, v2, bad1, bad2 })
        std::filesystem::remove(path);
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
