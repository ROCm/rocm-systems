// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "mock_database.hpp"
#include "temp_path.hpp"

#include <profiler-hub/cpp/writer.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

namespace
{

namespace types = profiler_hub::writer_types;

using profiler_hub::writer_t;
using profiler_hub::writer::statement_id;
using profiler_hub::writer::value_t;
using profiler_hub::writer::test::mock_database_t;
using profiler_hub::writer::test::mock_storage_factory_t;
using profiler_hub::writer::test::null_storage_factory_t;

using ::testing::_;
using ::testing::AllOf;
using ::testing::AnyNumber;
using ::testing::AnyOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::InSequence;
using ::testing::IsEmpty;
using ::testing::Mock;
using ::testing::NotNull;
using ::testing::Property;
using ::testing::StrEq;
using ::testing::Throw;
using ::testing::ThrowsMessage;
using ::testing::VariantWith;

static_assert(std::is_same_v<types::node_info_t, profiler_hub::writer::v1::node_info_t>);
static_assert(sizeof(writer_t) == sizeof(void*));
static_assert(!std::is_copy_constructible_v<writer_t>);
static_assert(!std::is_move_constructible_v<writer_t>);

constexpr std::size_t node_id   = 11;
constexpr std::size_t pid       = 22;
constexpr std::size_t tid       = 33;
constexpr std::size_t stream_id = 44;
constexpr std::size_t queue_id  = 55;
constexpr std::size_t object_id = 66;
constexpr std::size_t symbol_id = 77;
constexpr std::size_t other_pid = 88;  // see register_other_processes()

constexpr std::int64_t other_process_row = 2;

constexpr auto gpu_0 = types::agent_unique_id_t{ .agent_type = "GPU", .type_index = 0 };
constexpr auto track_name = std::string_view{ "track" };

const value_t null{};

value_t
number(std::int64_t value)
{
    return value;
}

value_t
text(std::string_view value)
{
    return value;
}

const value_t no_json = text("{}");

types::event_data_t
make_event(std::string_view category)
{
    types::event_data_t event;
    event.event_category = category;
    return event;
}

constexpr std::size_t unknown = 999;  // an id that is never registered

struct call_t
{
    std::string           name;
    std::function<void()> run;
};

template <typename Exception>
void
expect_each_throws(const std::vector<call_t>& calls)
{
    for(const auto& call : calls)
    {
        EXPECT_THROW(call.run(), Exception) << call.name;
    }
}

/** One id of a trace environment, and how to break it. */
struct environment_id_t
{
    std::string                                      name;
    std::function<void(types::trace_environment_t&)> unset;
    std::function<void(types::trace_environment_t&)> make_unknown;
};

const std::vector<environment_id_t> environment_ids{
    { .name  = "node",
      .unset = [](auto& env) { env.node_id.reset(); },
      .make_unknown = [](auto& env) { env.node_id = unknown; } },
    { .name  = "process",
      .unset = [](auto& env) { env.process_id.reset(); },
      .make_unknown = [](auto& env) { env.process_id = unknown; } },
    { .name  = "thread",
      .unset = [](auto& env) { env.thread_id.reset(); },
      .make_unknown = [](auto& env) { env.thread_id = unknown; } },
    { .name  = "agent",
      .unset = [](auto& env) { env.agent_id.reset(); },
      .make_unknown =
          [](auto& env) {
              env.agent_id =
                  types::agent_unique_id_t{ .agent_type = "GPU", .type_index = unknown };
          } },
    { .name  = "queue",
      .unset = [](auto& env) { env.queue_id.reset(); },
      .make_unknown = [](auto& env) { env.queue_id = unknown; } },
    { .name  = "stream",
      .unset = [](auto& env) { env.stream_id.reset(); },
      .make_unknown = [](auto& env) { env.stream_id = unknown; } },
};

/** A writer on a mock database whose construction is already behind it. */
class writer_v1_test : public ::testing::Test
{
protected:
    void SetUp() override
    {
        m_path = profiler_hub::writer::test::temp_trace_path();
        std::filesystem::remove(m_path);

        EXPECT_CALL(m_db, exec(_)).Times(AnyNumber());
        EXPECT_CALL(m_db, prepare(_)).WillRepeatedly([this](const std::string& sql) {
            // "INSERT INTO rocpd_info_node_<uuid>": the uuid is 36 characters long.
            static const std::regex table{ "INSERT INTO (\\w+)_\\w{36}\\s" };
            std::smatch             match;
            const bool              is_insert = std::regex_search(sql, match, table);
            if(!is_insert) EXPECT_THAT(sql, AnyOf("BEGIN", "COMMIT", "ROLLBACK"));
            const auto id = static_cast<statement_id>(m_statements.size());
            m_statements.emplace(is_insert ? match[1].str() : sql, id);
            return id;
        });
        m_writer = std::make_unique<writer_t>(m_path, m_factory);
        Mock::VerifyAndClearExpectations(&m_db);
    }

    void TearDown() override { std::filesystem::remove(m_path); }

    /** The INSERT of a table, or the statement "BEGIN", "COMMIT" or "ROLLBACK". */
    [[nodiscard]] statement_id stmt(const std::string& name) const
    {
        return m_statements.at(name);
    }

    /** Registers one entity of every kind. Every row id is 0, or the client's id. */
    void register_everything()
    {
        EXPECT_CALL(m_db, run_row(_, _)).Times(AnyNumber());
        register_entities();
        Mock::VerifyAndClearExpectations(&m_db);
    }

    /** The calls of register_everything(), without expecting anything. */
    void register_entities()
    {
        m_writer->register_node_info(
            { .node_id = node_id, .hash = 1, .machine_id = "m" });
        m_writer->register_process_info({ .pid = pid, .node_id = node_id });
        m_writer->register_thread_info(
            { .thread_id = tid, .node_id = node_id, .process_id = pid });
        m_writer->register_agent_info(
            { .unique_id = gpu_0, .node_id = node_id, .process_id = pid });
        m_writer->register_stream_info(
            { .stream_id = stream_id, .node_id = node_id, .process_id = pid });
        m_writer->register_queue_info(
            { .queue_id = queue_id, .node_id = node_id, .process_id = pid });
        m_writer->register_code_object_info(
            { .id = object_id, .node_id = node_id, .process_id = pid });
        m_writer->register_kernel_symbol_info({ .id          = symbol_id,
                                                .node_id     = node_id,
                                                .process_id  = pid,
                                                .code_obj_id = object_id });
        m_writer->register_pmc_info({ .unique_id  = { .name = "pmc", .agent_id = gpu_0 },
                                      .symbol     = "pmc",
                                      .node_id    = node_id,
                                      .process_id = pid });
        m_writer->register_track_info({ .name       = track_name,  // string row 0
                                        .node_id    = node_id,
                                        .process_id = pid,
                                        .thread_id  = tid });
    }

    /**
     * Registers two more processes after register_everything(). The row id of other_pid
     * then differs from every other id in the row, so swapped columns are noticed.
     */
    void register_other_processes()
    {
        EXPECT_CALL(m_db, run_row(stmt("rocpd_info_process"), _)).Times(2);
        m_writer->register_process_info({ .pid = other_pid + 1, .node_id = node_id });
        m_writer->register_process_info({ .pid = other_pid, .node_id = node_id });
        Mock::VerifyAndClearExpectations(&m_db);
    }

    [[nodiscard]] static types::trace_environment_t make_environment()
    {
        types::trace_environment_t environment;
        environment.node_id    = node_id;
        environment.process_id = pid;
        environment.thread_id  = tid;
        environment.agent_id   = gpu_0;
        environment.stream_id  = stream_id;
        environment.queue_id   = queue_id;
        return environment;
    }

    [[nodiscard]] static types::region_data_t make_region()
    {
        types::region_data_t region{};
        region.start_timestamp = 100;
        region.end_timestamp   = 200;
        region.name            = "region";
        return region;
    }

    [[nodiscard]] static types::kernel_dispatch_data_t make_dispatch()
    {
        types::kernel_dispatch_data_t dispatch;
        dispatch.start_timestamp  = 300;
        dispatch.kernel_symbol_id = symbol_id;
        dispatch.code_object_id   = object_id;
        return dispatch;
    }

    [[nodiscard]] static types::memory_copy_data_t make_copy()
    {
        types::memory_copy_data_t copy;
        copy.start_timestamp = 400;
        copy.name            = "copy";
        return copy;
    }

    [[nodiscard]] static types::memory_alloc_data_t make_alloc()
    {
        types::memory_alloc_data_t alloc;
        alloc.start_timestamp = 500;
        return alloc;
    }

    /** Breaks each id of the environment in turn. The mock allows no database call. */
    void check_environment_ids(
        const std::function<void(const types::trace_environment_t&)>& insert,
        const std::set<std::string>&                                  required,
        const std::set<std::string>&                                  optional)
    {
        for(const auto& id : environment_ids)
        {
            if(required.contains(id.name))
            {
                auto environment = make_environment();
                id.unset(environment);
                EXPECT_THROW(insert(environment), std::invalid_argument)
                    << id.name << " not set";
            }
            if(required.contains(id.name) || optional.contains(id.name))
            {
                auto environment = make_environment();
                id.make_unknown(environment);
                EXPECT_THROW(insert(environment), std::runtime_error)
                    << id.name << " not registered";
            }
        }
    }

    /** Expects one insert whose last row is the sample on the registered track. */
    void expect_insert_with_sample(const std::string& table, std::int64_t timestamp)
    {
        EXPECT_CALL(m_db, run_row(stmt("BEGIN"), IsEmpty()));
        EXPECT_CALL(m_db, run_row(stmt("rocpd_event"), _));
        EXPECT_CALL(m_db, run_row(stmt(table), _));
        EXPECT_CALL(m_db,
                    run_row(stmt("rocpd_sample"),
                            ElementsAre(_, number(0), number(timestamp), _, no_json)));
        EXPECT_CALL(m_db, run_row(stmt("COMMIT"), IsEmpty()));
    }

    std::string                         m_path;
    mock_storage_factory_t              m_factory;
    mock_database_t&                    m_db = m_factory.database();
    std::map<std::string, statement_id> m_statements;
    std::unique_ptr<writer_t>           m_writer;
};

// ---------------------------------- Construction ----------------------------------

TEST(writer_v1_api_test, only_version_1_is_supported)
{
    EXPECT_TRUE(profiler_hub::is_writer_api_supported(1));
    for(const std::int32_t version : { -1, 0, 2, 99 })
    {
        EXPECT_FALSE(profiler_hub::is_writer_api_supported(version)) << version;
    }
}

TEST(writer_v1_api_test, factory_without_storage_throws)
{
    null_storage_factory_t factory;
    EXPECT_THROW(writer_t("unused.db", factory), std::runtime_error);
}

TEST_F(writer_v1_test, construction_prepares_every_statement_once)
{
    EXPECT_EQ(m_statements.size(), 3U + 19U);
}

TEST_F(writer_v1_test, construction_creates_schema_3_0_1_in_one_transaction)
{
    mock_storage_factory_t factory;
    auto&                  db = factory.database();

    std::string schema;
    {
        const InSequence sequence;
        EXPECT_CALL(db, exec(StrEq("BEGIN")));
        EXPECT_CALL(db, exec(HasSubstr("rocpd_")))
            .Times(6)
            .WillRepeatedly([&](const auto& sql) { schema += sql; });
        EXPECT_CALL(db, exec(StrEq("COMMIT")));
        EXPECT_CALL(db, prepare(_)).Times(3 + 19);
    }
    const writer_t writer{ m_path, factory };

    EXPECT_THAT(schema, HasSubstr(R"(("schema_version", "3.0.1"))"));
    EXPECT_EQ(schema.find("{{"), std::string::npos);

    // guid: a uuid version 7. uuid, the table suffix: the same with underscores.
    std::smatch      guid;
    const std::regex uuid_v7{
        R"re(\("guid", "([0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12})"\))re"
    };
    ASSERT_TRUE(std::regex_search(schema, guid, uuid_v7));
    const auto suffix = "_" + std::regex_replace(guid[1].str(), std::regex{ "-" }, "_");
    EXPECT_THAT(schema, HasSubstr("rocpd_metadata" + suffix));
    EXPECT_THAT(schema, HasSubstr("(\"uuid\", \"" + suffix + "\")"));
}

TEST_F(writer_v1_test, failing_schema_is_rolled_back)
{
    mock_storage_factory_t factory;
    auto&                  db = factory.database();
    const InSequence       sequence;
    EXPECT_CALL(db, exec(StrEq("BEGIN")));
    EXPECT_CALL(db, exec(HasSubstr("rocpd_")))
        .WillOnce(Throw(std::runtime_error{ "forced" }));
    EXPECT_CALL(db, exec(StrEq("ROLLBACK")));

    EXPECT_THROW(writer_t(m_path, factory), std::runtime_error);
}

TEST_F(writer_v1_test, existing_file_throws_before_the_database_is_used)
{
    std::ofstream{ m_path } << "keep me";

    mock_storage_factory_t factory;  // strict: any call to the database fails the test
    EXPECT_THROW(writer_t(m_path, factory), std::runtime_error);
    EXPECT_EQ(std::filesystem::file_size(m_path), 7U);
}

TEST_F(writer_v1_test, missing_parent_directory_is_created)
{
    const auto root = std::filesystem::path{ m_path + ".d" };
    std::filesystem::remove_all(root);

    mock_storage_factory_t factory;
    EXPECT_CALL(factory.database(), exec(_)).Times(AnyNumber());
    EXPECT_CALL(factory.database(), prepare(_)).Times(AnyNumber());
    const writer_t writer{ (root / "a" / "trace.db").string(), factory };

    EXPECT_TRUE(std::filesystem::is_directory(root / "a"));
    std::filesystem::remove_all(root);
}

TEST(writer_v1_api_test, empty_path_throws)
{
    mock_storage_factory_t factory;  // strict: any call to the database fails the test
    EXPECT_THROW(writer_t("", factory), std::runtime_error);
}

TEST(writer_v1_api_test, relative_path_is_resolved_at_construction)
{
    const std::string      name = ":memory:";  // special to SQLite unless absolute
    mock_storage_factory_t factory;
    auto&                  db = factory.database();
    EXPECT_CALL(db, exec(_)).Times(AnyNumber());
    EXPECT_CALL(db, prepare(_)).Times(AnyNumber());
    writer_t writer{ name, factory };

    EXPECT_CALL(db, backup_to(StrEq(std::filesystem::absolute(name).string())));
    writer.flush_in_memory_data_to_disk();
}

TEST_F(writer_v1_test, failing_schema_rollback_keeps_the_original_exception)
{
    mock_storage_factory_t factory;
    auto&                  db = factory.database();
    const InSequence       sequence;
    EXPECT_CALL(db, exec(StrEq("BEGIN")));
    EXPECT_CALL(db, exec(HasSubstr("rocpd_")))
        .WillOnce(Throw(std::runtime_error{ "original" }));
    EXPECT_CALL(db, exec(StrEq("ROLLBACK")))
        .WillOnce(Throw(std::runtime_error{ "rollback" }));
    try
    {
        const writer_t writer{ m_path, factory };
        FAIL() << "expected an exception";
    } catch(const std::runtime_error& error)
    {
        EXPECT_STREQ(error.what(), "original");
    }
}

TEST_F(writer_v1_test, unsupported_api_version_throws_before_the_database_is_used)
{
    mock_storage_factory_t factory;
    const auto             version_2 = static_cast<profiler_hub::writer::api_version>(2);
    EXPECT_THROW(static_cast<void>(factory.make(m_path, version_2)), std::runtime_error);
}

TEST_F(writer_v1_test, parent_directory_that_cannot_be_created_throws)
{
    std::ofstream{ m_path } << "a file, not a directory";

    mock_storage_factory_t factory;
    EXPECT_THROW(writer_t(m_path + "/trace.db", factory), std::runtime_error);
}

// ------------------------------------ Register ------------------------------------

TEST_F(writer_v1_test, every_entity_is_registered_only_once)
{
    register_everything();
    register_entities();  // the strict mock allows no call at all
}

TEST_F(writer_v1_test, unregistered_references_are_rejected_on_every_register)
{
    register_everything();
    auto& writer = *m_writer;

    std::vector<call_t> calls{
        { .name = "process: node",
          .run =
              [&] { writer.register_process_info({ .pid = 1, .node_id = unknown }); } },
        { .name = "track: node",
          .run =
              [&] { writer.register_track_info({ .name = "t", .node_id = unknown }); } },
        { .name = "track: process",
          .run =
              [&] {
                  writer.register_track_info(
                      { .name = "t", .node_id = node_id, .process_id = unknown });
              } },
        { .name = "track: thread",
          .run =
              [&] {
                  writer.register_track_info(
                      { .name = "t", .node_id = node_id, .thread_id = unknown });
              } },
        { .name = "code object: agent",
          .run =
              [&] {
                  writer.register_code_object_info(
                      { .id         = 1,
                        .node_id    = node_id,
                        .process_id = pid,
                        .agent_id   = types::agent_unique_id_t{ .agent_type = "GPU",
                                                                .type_index = unknown } });
              } },
        { .name = "kernel symbol: code object",
          .run =
              [&] {
                  writer.register_kernel_symbol_info({ .id          = 1,
                                                       .node_id     = node_id,
                                                       .process_id  = pid,
                                                       .code_obj_id = unknown });
              } },
    };
    struct owner_t
    {
        std::string name;
        std::size_t node;
        std::size_t process;
    };
    for(const auto& owner :
        { owner_t{ .name = "node", .node = unknown, .process = pid },
          owner_t{ .name = "process", .node = node_id, .process = unknown } })
    {
        const auto node    = owner.node;
        const auto process = owner.process;
        calls.push_back(
            { .name = "thread: " + owner.name, .run = [&writer, node, process] {
                 writer.register_thread_info(
                     { .thread_id = 1, .node_id = node, .process_id = process });
             } });
        calls.push_back(
            { .name = "agent: " + owner.name, .run = [&writer, node, process] {
                 writer.register_agent_info(
                     { .unique_id  = { .agent_type = "GPU", .type_index = 1 },
                       .node_id    = node,
                       .process_id = process });
             } });
        calls.push_back(
            { .name = "stream: " + owner.name, .run = [&writer, node, process] {
                 writer.register_stream_info(
                     { .stream_id = 1, .node_id = node, .process_id = process });
             } });
        calls.push_back(
            { .name = "queue: " + owner.name, .run = [&writer, node, process] {
                 writer.register_queue_info(
                     { .queue_id = 1, .node_id = node, .process_id = process });
             } });
        calls.push_back(
            { .name = "code object: " + owner.name, .run = [&writer, node, process] {
                 writer.register_code_object_info(
                     { .id = 1, .node_id = node, .process_id = process });
             } });
        calls.push_back(
            { .name = "kernel symbol: " + owner.name, .run = [&writer, node, process] {
                 writer.register_kernel_symbol_info({ .id          = 1,
                                                      .node_id     = node,
                                                      .process_id  = process,
                                                      .code_obj_id = object_id });
             } });
        calls.push_back({ .name = "pmc: " + owner.name, .run = [&writer, node, process] {
                             writer.register_pmc_info({ .unique_id  = { .name = "other" },
                                                        .symbol     = "other",
                                                        .node_id    = node,
                                                        .process_id = process });
                         } });
    }
    expect_each_throws<std::runtime_error>(calls);
}

TEST_F(writer_v1_test, tracks_differ_by_name_process_and_thread)
{
    register_everything();  // has the track with this name, process and thread
    EXPECT_CALL(m_db, run_row(stmt("rocpd_string"), _)).Times(1);  // only for "other"
    EXPECT_CALL(m_db, run_row(stmt("rocpd_track"), _)).Times(3);
    for(std::uint32_t repeat = 0; repeat < 2; ++repeat)
    {
        m_writer->register_track_info({ .name = track_name, .node_id = node_id });
        m_writer->register_track_info(
            { .name = track_name, .node_id = node_id, .process_id = pid });
        m_writer->register_track_info(
            { .name = "other", .node_id = node_id, .process_id = pid, .thread_id = tid });
    }
}

TEST_F(writer_v1_test, empty_track_name_is_rejected_on_register)
{
    register_everything();  // from here on the strict mock allows no call at all
    for(const auto empty : { std::string_view{}, std::string_view{ "" } })
    {
        EXPECT_THROW(m_writer->register_track_info({ .name = empty, .node_id = node_id }),
                     std::invalid_argument);
    }
}

TEST_F(writer_v1_test, register_process_writes_one_row_without_transaction)
{
    EXPECT_CALL(m_db, run_row(stmt("rocpd_info_node"), _));
    m_writer->register_node_info({ .node_id = node_id, .hash = 1, .machine_id = "m" });

    types::process_info_t process;
    process.ppid    = 1;
    process.pid     = pid;
    process.init    = 2;
    process.fini    = 3;
    process.start   = 4;
    process.end     = 5;
    process.command = "app";
    process.node_id = node_id;

    EXPECT_CALL(m_db, run_row(stmt("BEGIN"), _)).Times(0);
    EXPECT_CALL(m_db,
                run_row(stmt("rocpd_info_process"),
                        ElementsAre(number(0),
                                    number(node_id),
                                    number(1),
                                    number(pid),
                                    number(2),
                                    number(3),
                                    number(4),
                                    number(5),
                                    text("app"),
                                    no_json,
                                    no_json)))
        .Times(1);
    m_writer->register_process_info(process);
    m_writer->register_process_info(process);  // already registered: nothing happens
}

TEST_F(writer_v1_test, process_command_distinguishes_missing_and_empty_text)
{
    EXPECT_CALL(m_db, run_row(stmt("rocpd_info_node"), _));
    m_writer->register_node_info({ .node_id = node_id, .hash = 1, .machine_id = "m" });

    static constexpr std::size_t command_column = 8;
    const auto                   expect_command = [&](const auto& matcher) {
        EXPECT_CALL(m_db, run_row(stmt("rocpd_info_process"), _))
            .WillOnce([matcher](auto, const std::vector<value_t>& row) {
                ASSERT_GT(row.size(), command_column);
                EXPECT_THAT(row[command_column], matcher);
            });
    };
    // SQLite stores a text without data as NULL, so an empty text must point to data.
    const auto empty_text = VariantWith<std::string_view>(
        AllOf(IsEmpty(), Property("data", &std::string_view::data, NotNull())));

    expect_command(null);
    m_writer->register_process_info({ .pid = 1, .node_id = node_id });
    Mock::VerifyAndClearExpectations(&m_db);

    expect_command(empty_text);
    m_writer->register_process_info(
        { .pid = 2, .command = std::string_view{}, .node_id = node_id });
    Mock::VerifyAndClearExpectations(&m_db);

    expect_command(empty_text);
    m_writer->register_process_info({ .pid = 3, .command = "", .node_id = node_id });
}

TEST_F(writer_v1_test, register_uses_row_ids_of_referenced_entities)
{
    EXPECT_CALL(m_db, run_row(_, _)).Times(AnyNumber());
    m_writer->register_node_info({ .node_id = node_id, .hash = 1, .machine_id = "m" });
    m_writer->register_process_info({ .pid = 1, .node_id = node_id });
    m_writer->register_process_info({ .pid = pid, .node_id = node_id });  // row id 1

    EXPECT_CALL(m_db,
                run_row(stmt("rocpd_info_thread"),
                        ElementsAre(number(0),
                                    number(node_id),
                                    number(7),
                                    number(1),
                                    number(tid),
                                    text("main"),
                                    number(0),
                                    number(0),
                                    no_json)));
    m_writer->register_thread_info({ .parent_process_id = 7,
                                     .thread_id         = tid,
                                     .name              = "main",
                                     .node_id           = node_id,
                                     .process_id        = pid });
}

TEST_F(writer_v1_test, node_binds_every_column)
{
    EXPECT_CALL(m_db,
                run_row(stmt("rocpd_info_node"),
                        ElementsAre(number(node_id),
                                    number(1),
                                    text("machine"),
                                    text("system"),
                                    text("host"),
                                    text("release"),
                                    text("version"),
                                    text("hardware"),
                                    text("domain"))));
    m_writer->register_node_info({ .node_id       = node_id,
                                   .hash          = 1,
                                   .machine_id    = "machine",
                                   .system_name   = "system",
                                   .hostname      = "host",
                                   .release       = "release",
                                   .version       = "version",
                                   .hardware_name = "hardware",
                                   .domain_name   = "domain" });
}

TEST_F(writer_v1_test, agent_binds_every_column)
{
    register_everything();
    register_other_processes();
    EXPECT_CALL(m_db,
                run_row(stmt("rocpd_info_agent"),
                        ElementsAre(number(1),
                                    number(node_id),
                                    number(other_process_row),
                                    text("NIC"),
                                    number(3),
                                    number(4),
                                    number(5),
                                    number(6),
                                    text("name"),
                                    text("model"),
                                    text("vendor"),
                                    text("product"),
                                    text("user"),
                                    text(R"({"a":1})"))));
    m_writer->register_agent_info({ .unique_id = { .agent_type = "NIC", .type_index = 5 },
                                    .absolute_index = 3,
                                    .logical_index  = 4,
                                    .uuid           = 6,
                                    .name           = "name",
                                    .model_name     = "model",
                                    .vendor_name    = "vendor",
                                    .product_name   = "product",
                                    .user_name      = "user",
                                    .extdata        = R"({"a":1})",
                                    .node_id        = node_id,
                                    .process_id     = other_pid });
}

TEST_F(writer_v1_test, pmc_binds_every_column)
{
    register_everything();
    register_other_processes();
    EXPECT_CALL(m_db,
                run_row(stmt("rocpd_info_pmc"),
                        ElementsAre(number(1),
                                    number(node_id),
                                    number(other_process_row),
                                    number(0),
                                    text("NIC"),
                                    number(3),
                                    number(4),
                                    text("name"),
                                    text("symbol"),
                                    text("description"),
                                    text("long description"),
                                    text("component"),
                                    text("units"),
                                    text("ACCUM"),
                                    text("block"),
                                    text("expression"),
                                    number(5),
                                    number(6),
                                    text(R"({"p":1})"))));
    m_writer->register_pmc_info({ .unique_id   = { .name = "name", .agent_id = gpu_0 },
                                  .target_arch = "NIC",
                                  .event_code  = 3,
                                  .instance_id = 4,
                                  .symbol      = "symbol",
                                  .description = "description",
                                  .long_description = "long description",
                                  .component        = "component",
                                  .units            = "units",
                                  .value_type       = "ACCUM",
                                  .block            = "block",
                                  .expression       = "expression",
                                  .is_constant      = 5,
                                  .is_derived       = 6,
                                  .extdata          = R"({"p":1})",
                                  .node_id          = node_id,
                                  .process_id       = other_pid });
}

TEST_F(writer_v1_test, stream_binds_every_column)
{
    register_everything();
    register_other_processes();
    EXPECT_CALL(m_db,
                run_row(stmt("rocpd_info_stream"),
                        ElementsAre(number(1),
                                    number(node_id),
                                    number(other_process_row),
                                    text("stream"),
                                    text(R"({"s":1})"))));
    m_writer->register_stream_info({ .stream_id  = 5,
                                     .name       = "stream",
                                     .extdata    = R"({"s":1})",
                                     .node_id    = node_id,
                                     .process_id = other_pid });
}

TEST_F(writer_v1_test, queue_binds_every_column)
{
    register_everything();
    register_other_processes();
    EXPECT_CALL(m_db,
                run_row(stmt("rocpd_info_queue"),
                        ElementsAre(number(1),
                                    number(node_id),
                                    number(other_process_row),
                                    text("queue"),
                                    text(R"({"q":1})"))));
    m_writer->register_queue_info({ .queue_id   = 5,
                                    .name       = "queue",
                                    .extdata    = R"({"q":1})",
                                    .node_id    = node_id,
                                    .process_id = other_pid });
}

TEST_F(writer_v1_test, code_object_binds_every_column)
{
    register_everything();
    register_other_processes();
    EXPECT_CALL(m_db,
                run_row(stmt("rocpd_info_code_object"),
                        ElementsAre(number(67),
                                    number(node_id),
                                    number(other_process_row),
                                    number(0),
                                    text("uri"),
                                    number(3),
                                    number(4),
                                    number(5),
                                    text("MEMORY"),
                                    text(R"({"c":1})"))));
    m_writer->register_code_object_info({ .id           = 67,
                                          .uri          = "uri",
                                          .load_base    = 3,
                                          .load_size    = 4,
                                          .load_delta   = 5,
                                          .storage_type = "MEMORY",
                                          .extdata      = R"({"c":1})",
                                          .node_id      = node_id,
                                          .process_id   = other_pid,
                                          .agent_id     = gpu_0 });
}

TEST_F(writer_v1_test, kernel_symbol_binds_every_column)
{
    register_everything();
    register_other_processes();
    types::kernel_symbol_info_t symbol;
    symbol.id                        = 78;
    symbol.name                      = "name";
    symbol.display_name              = "display name";
    symbol.kernel_object             = 3;
    symbol.kernarg_segment_size      = 4;
    symbol.kernarg_segment_alignment = 5;
    symbol.group_segment_size        = 6;
    symbol.private_segment_size      = 7;
    symbol.sgpr_count                = 8;
    symbol.arch_vgpr_count           = 9;
    symbol.accum_vgpr_count          = 10;
    symbol.extdata                   = R"({"k":1})";
    symbol.node_id                   = node_id;
    symbol.process_id                = other_pid;
    symbol.code_obj_id               = object_id;

    EXPECT_CALL(m_db,
                run_row(stmt("rocpd_info_kernel_symbol"),
                        ElementsAre(number(78),
                                    number(node_id),
                                    number(other_process_row),
                                    number(object_id),
                                    text("name"),
                                    text("display name"),
                                    number(3),
                                    number(4),
                                    number(5),
                                    number(6),
                                    number(7),
                                    number(8),
                                    number(9),
                                    number(10),
                                    text(R"({"k":1})"))));
    m_writer->register_kernel_symbol_info(symbol);
}

TEST_F(writer_v1_test, register_with_unregistered_reference_writes_nothing)
{
    EXPECT_THROW(m_writer->register_process_info({ .pid = pid, .node_id = node_id }),
                 std::runtime_error);

    register_everything();
    EXPECT_THROW(m_writer->register_thread_info(
                     { .thread_id = 1, .node_id = node_id, .process_id = 999 }),
                 std::runtime_error);
    EXPECT_THROW(
        m_writer->register_kernel_symbol_info(
            { .id = 1, .node_id = node_id, .process_id = pid, .code_obj_id = 999 }),
        std::runtime_error);
    EXPECT_THROW(
        m_writer->register_pmc_info(
            { .unique_id  = { .name     = "p",
                              .agent_id = types::agent_unique_id_t{ .agent_type = "CPU",
                                                                    .type_index = 9 } },
              .symbol     = "p",
              .node_id    = node_id,
              .process_id = pid }),
        std::runtime_error);
}

TEST_F(writer_v1_test, refused_register_can_be_repeated)
{
    EXPECT_CALL(m_db, run_row(stmt("rocpd_info_node"), _))
        .WillOnce(Throw(std::runtime_error{ "forced" }))
        .WillOnce([](auto, const auto&) {});
    const types::node_info_t node{ .node_id = node_id, .hash = 1, .machine_id = "m" };
    EXPECT_THROW(m_writer->register_node_info(node), std::runtime_error);
    m_writer->register_node_info(node);
}

TEST_F(writer_v1_test, values_outside_the_check_sets_are_rejected_on_register)
{
    register_everything();

    EXPECT_THROW(m_writer->register_agent_info(
                     { .unique_id  = { .agent_type = "FPGA", .type_index = 1 },
                       .node_id    = node_id,
                       .process_id = pid }),
                 std::invalid_argument);

    types::pmc_info_t pmc;
    pmc.unique_id  = { .name = "other", .agent_id = gpu_0 };
    pmc.symbol     = "other";
    pmc.node_id    = node_id;
    pmc.process_id = pid;

    pmc.target_arch = "FPGA";
    EXPECT_THROW(m_writer->register_pmc_info(pmc), std::invalid_argument);
    pmc.target_arch = "GPU";
    pmc.value_type  = "SOMETHING";
    EXPECT_THROW(m_writer->register_pmc_info(pmc), std::invalid_argument);

    types::code_object_info_t code_object;
    code_object.id           = 1;
    code_object.node_id      = node_id;
    code_object.process_id   = pid;
    code_object.storage_type = "TAPE";
    EXPECT_THROW(m_writer->register_code_object_info(code_object), std::invalid_argument);
}

TEST_F(writer_v1_test, allowed_agent_types_are_accepted)
{
    register_everything();
    EXPECT_CALL(m_db, run_row(stmt("rocpd_info_agent"), _)).Times(4);
    for(const std::optional<std::string_view> type :
        { std::optional<std::string_view>{}, { "CPU" }, { "GPU" }, { "NIC" } })
    {
        m_writer->register_agent_info(
            { .unique_id  = { .agent_type = type, .type_index = 5 },
              .node_id    = node_id,
              .process_id = pid });
    }
}

TEST_F(writer_v1_test, pmcs_of_different_agents_are_different)
{
    register_everything();
    EXPECT_CALL(m_db, run_row(stmt("rocpd_info_pmc"), _)).Times(1);
    // "pmc" exists for gpu_0. Without agent it is another counter.
    const types::pmc_info_t pmc{ .unique_id = { .name = "pmc", .agent_id = std::nullopt },
                                 .symbol    = "pmc",
                                 .node_id   = node_id,
                                 .process_id = pid };

    const types::pmc_info_unique_id_t on_gpu{ .name = "pmc", .agent_id = gpu_0 };
    EXPECT_NE(pmc.unique_id, on_gpu);
    EXPECT_NE(on_gpu, pmc.unique_id);
    EXPECT_EQ(pmc.unique_id,
              (types::pmc_info_unique_id_t{ .name = "pmc", .agent_id = std::nullopt }));
    EXPECT_EQ(on_gpu, (types::pmc_info_unique_id_t{ .name = "pmc", .agent_id = gpu_0 }));
    EXPECT_NE(on_gpu,
              (types::pmc_info_unique_id_t{ .name = "other", .agent_id = gpu_0 }));
    EXPECT_NE(
        on_gpu,
        (types::pmc_info_unique_id_t{ .name     = "pmc",
                                      .agent_id = types::agent_unique_id_t{
                                          .agent_type = "GPU", .type_index = 1 } }));
    m_writer->register_pmc_info(pmc);
    m_writer->register_pmc_info(pmc);
}

TEST_F(writer_v1_test, register_string_writes_each_string_once)
{
    EXPECT_CALL(m_db, run_row(stmt("rocpd_string"), ElementsAre(number(0), text("a"))));
    EXPECT_CALL(m_db, run_row(stmt("rocpd_string"), ElementsAre(number(1), text("b"))));
    m_writer->register_string("a");
    m_writer->register_string("b");
    m_writer->register_string("a");
    EXPECT_THROW(m_writer->register_string(""), std::invalid_argument);
}

TEST_F(writer_v1_test, equal_strings_share_one_row_id)
{
    register_everything();
    EXPECT_CALL(m_db,
                run_row(stmt("rocpd_string"), ElementsAre(number(1), text("shared"))))
        .Times(1);
    m_writer->register_string("shared");
    m_writer->register_string("shared");

    auto region  = make_region();
    region.name  = "shared";
    region.event = make_event("shared");

    // Every use, also in a later insert, refers to string row 1.
    constexpr std::int32_t insert_count = 2;
    EXPECT_CALL(m_db, run_row(stmt("BEGIN"), IsEmpty())).Times(insert_count);
    EXPECT_CALL(m_db,
                run_row(stmt("rocpd_event"), ElementsAre(_, number(1), _, _, _, _, _, _)))
        .Times(insert_count);
    EXPECT_CALL(
        m_db,
        run_row(stmt("rocpd_region"), ElementsAre(_, _, _, _, _, _, number(1), _, _)))
        .Times(insert_count);
    EXPECT_CALL(m_db, run_row(stmt("COMMIT"), IsEmpty())).Times(insert_count);
    for(std::int32_t count = 0; count < insert_count; ++count)
    {
        m_writer->insert_region_data(region, make_environment());
    }
}

TEST_F(writer_v1_test, register_track_interns_its_name)
{
    register_everything();
    const InSequence sequence;
    EXPECT_CALL(m_db, run_row(stmt("rocpd_string"), ElementsAre(number(1), text("new"))));
    EXPECT_CALL(
        m_db,
        run_row(stmt("rocpd_track"),
                ElementsAre(number(1), number(node_id), null, null, number(1), no_json)));
    m_writer->register_track_info({ .name = "new", .node_id = node_id });
}

// ------------------------------------- Insert -------------------------------------

TEST_F(writer_v1_test, region_with_event_args_and_track_writes_all_rows_in_order)
{
    register_everything();

    auto region                  = make_region();
    region.event                 = make_event("category");
    region.event->stack_id       = 1;
    region.event->correlation_id = 3;
    region.args      = { { .position = 0, .type = "int", .name = "n", .value = "5" },
                         { .position = 1, .type = "void*", .name = "p" } };
    auto environment = make_environment();
    environment.track_name = track_name;

    const InSequence sequence;
    EXPECT_CALL(m_db, run_row(stmt("BEGIN"), IsEmpty()));
    EXPECT_CALL(m_db,
                run_row(stmt("rocpd_string"), ElementsAre(number(1), text("region"))));
    EXPECT_CALL(m_db,
                run_row(stmt("rocpd_string"), ElementsAre(number(2), text("category"))));
    EXPECT_CALL(m_db,
                run_row(stmt("rocpd_event"),
                        ElementsAre(number(0),
                                    number(2),
                                    number(1),
                                    null,
                                    number(3),
                                    no_json,
                                    no_json,
                                    no_json)));
    EXPECT_CALL(m_db,
                run_row(stmt("rocpd_region"),
                        ElementsAre(number(0),
                                    number(node_id),
                                    number(0),
                                    number(0),
                                    number(100),
                                    number(200),
                                    number(1),
                                    number(0),
                                    no_json)));
    EXPECT_CALL(m_db,
                run_row(stmt("rocpd_arg"),
                        ElementsAre(number(0),
                                    number(0),
                                    number(0),
                                    text("int"),
                                    text("n"),
                                    text("5"),
                                    no_json)));
    EXPECT_CALL(m_db,
                run_row(stmt("rocpd_arg"),
                        ElementsAre(number(1),
                                    number(0),
                                    number(1),
                                    text("void*"),
                                    text("p"),
                                    null,
                                    no_json)));
    EXPECT_CALL(
        m_db,
        run_row(stmt("rocpd_sample"),
                ElementsAre(number(0), number(0), number(100), number(0), no_json)));
    EXPECT_CALL(m_db, run_row(stmt("COMMIT"), IsEmpty()));

    m_writer->insert_region_data(region, environment);
}

TEST_F(writer_v1_test, region_without_event_writes_no_sample)
{
    register_everything();
    auto environment       = make_environment();
    environment.track_name = "not registered";  // not looked up, no sample is written

    const InSequence sequence;
    EXPECT_CALL(m_db, run_row(stmt("BEGIN"), IsEmpty()));
    EXPECT_CALL(m_db, run_row(stmt("rocpd_string"), _));
    EXPECT_CALL(m_db, run_row(stmt("rocpd_region"), _));
    EXPECT_CALL(m_db, run_row(stmt("COMMIT"), IsEmpty()));
    m_writer->insert_region_data(make_region(), environment);
}

TEST_F(writer_v1_test, call_stack_and_line_info_are_stored_as_json)
{
    register_everything();

    auto  region = make_region();
    auto& event  = region.event.emplace();

    types::program_counter_info_t location;
    location.function    = "main";
    location.line_number = 7;
    location.filename    = "bad\xFFname.c";  // not valid UTF-8
    event.call_stack.push_back(
        { .program_counter = location,
          .address_range   = types::address_range_info_t{
                .address_base = 1, .address_low = 2, .address_high = 3 } });
    types::source_code_info_t source;
    source.source_code_lines = { "int x;", "" };
    event.line_info_list.push_back({ .source_code = source });

    EXPECT_CALL(m_db, run_row(stmt("BEGIN"), IsEmpty()));
    EXPECT_CALL(m_db, run_row(stmt("COMMIT"), IsEmpty()));
    EXPECT_CALL(m_db, run_row(stmt("rocpd_string"), _));
    EXPECT_CALL(m_db, run_row(stmt("rocpd_region"), _));
    EXPECT_CALL(
        m_db,
        run_row(
            stmt("rocpd_event"),
            ElementsAre(number(0),
                        null,
                        null,
                        null,
                        null,
                        text("{\"frames\":[{\"address_range\":{\"address_base\":1,"
                             "\"address_high\":3,"
                             "\"address_low\":2,\"extdata\":\"{}\"},\"extdata\":\"{}\","
                             "\"program_counter\":{\"extdata\":\"{}\",\"filename\":"
                             "\"bad\xEF\xBF\xBDname.c\","
                             "\"function\":\"main\",\"line_number\":7}}]}"),
                        text("{\"entries\":[{\"source_code\":{\"extdata\":\"{}\","
                             "\"source_code_lines\":"
                             "[\"int x;\",\"\"]}}]}"),
                        no_json)));
    m_writer->insert_region_data(region, make_environment());
}

TEST_F(writer_v1_test, failed_commit_drops_the_strings_of_the_insert)
{
    register_everything();
    const auto region      = make_region();
    const auto environment = make_environment();

    const InSequence sequence;
    EXPECT_CALL(m_db, run_row(stmt("BEGIN"), IsEmpty()));
    EXPECT_CALL(m_db,
                run_row(stmt("rocpd_string"), ElementsAre(number(1), text("region"))));
    EXPECT_CALL(m_db, run_row(stmt("rocpd_region"), _));
    EXPECT_CALL(m_db, run_row(stmt("COMMIT"), IsEmpty()))
        .WillOnce(Throw(std::runtime_error{ "forced" }));
    EXPECT_CALL(m_db, run_row(stmt("ROLLBACK"), IsEmpty()));
    EXPECT_THROW(m_writer->insert_region_data(region, environment), std::runtime_error);

    // The string row is gone, so it is written again. Its first id is not reused.
    EXPECT_CALL(m_db, run_row(stmt("BEGIN"), IsEmpty()));
    EXPECT_CALL(m_db,
                run_row(stmt("rocpd_string"), ElementsAre(number(2), text("region"))));
    EXPECT_CALL(m_db, run_row(stmt("rocpd_region"), _));
    EXPECT_CALL(m_db, run_row(stmt("COMMIT"), IsEmpty()));
    m_writer->insert_region_data(region, environment);

    // Now it is known for good.
    EXPECT_CALL(m_db, run_row(stmt("BEGIN"), IsEmpty()));
    EXPECT_CALL(m_db, run_row(stmt("rocpd_region"), _));
    EXPECT_CALL(m_db, run_row(stmt("COMMIT"), IsEmpty()));
    m_writer->insert_region_data(region, environment);
}

TEST_F(writer_v1_test, failed_begin_throws_and_writes_nothing)
{
    register_everything();
    EXPECT_CALL(m_db, run_row(stmt("BEGIN"), IsEmpty()))
        .WillOnce(Throw(std::runtime_error{ "forced" }));
    EXPECT_THROW(m_writer->insert_region_data(make_region(), make_environment()),
                 std::runtime_error);
}

TEST_F(writer_v1_test,
       failed_rollback_preserves_the_original_exception_and_ends_the_writer)
{
    register_everything();
    const InSequence sequence;
    EXPECT_CALL(m_db, run_row(stmt("BEGIN"), IsEmpty()));
    EXPECT_CALL(m_db, run_row(stmt("rocpd_string"), _));  // one row is already written
    EXPECT_CALL(m_db, run_row(stmt("rocpd_region"), _))
        .WillOnce(Throw(std::runtime_error{ "original" }));
    EXPECT_CALL(m_db, run_row(stmt("ROLLBACK"), IsEmpty()))
        .WillOnce(Throw(std::runtime_error{ "rollback" }));
    try
    {
        m_writer->insert_region_data(make_region(), make_environment());
        FAIL() << "expected an exception";
    } catch(const std::runtime_error& error)
    {
        EXPECT_STREQ(error.what(), "original");
    }

    // The message tells this state from "already flushed".
    const auto unusable =
        ThrowsMessage<std::runtime_error>(HasSubstr("after a failed rollback"));
    EXPECT_THAT([&] { m_writer->register_string(track_name); }, unusable);
    EXPECT_THAT([&] { m_writer->insert_region_data(make_region(), make_environment()); },
                unusable);
    EXPECT_THAT([&] { m_writer->flush_in_memory_data_to_disk(); }, unusable);
}

TEST_F(writer_v1_test, bad_region_is_rejected_before_the_transaction)
{
    register_everything();  // from here on the strict mock allows no call at all
    const auto good_environment = make_environment();

    auto environment      = good_environment;
    environment.thread_id = std::nullopt;
    EXPECT_THROW(m_writer->insert_region_data(make_region(), environment),
                 std::invalid_argument);
    environment.thread_id = 999;
    EXPECT_THROW(m_writer->insert_region_data(make_region(), environment),
                 std::runtime_error);

    auto region = make_region();
    region.name = "";
    EXPECT_THROW(m_writer->insert_region_data(region, good_environment),
                 std::invalid_argument);

    region      = make_region();
    region.args = { { .type = "int", .name = "n" } };
    EXPECT_THROW(m_writer->insert_region_data(region, good_environment),
                 std::invalid_argument)
        << "args without event";

    region.event        = make_event("category");
    region.args[0].name = "";
    EXPECT_THROW(m_writer->insert_region_data(region, good_environment),
                 std::invalid_argument);

    region.args            = {};
    environment            = good_environment;
    environment.track_name = "not registered";
    EXPECT_THROW(m_writer->insert_region_data(region, environment), std::runtime_error);

    region.event = make_event("");
    EXPECT_THROW(m_writer->insert_region_data(region, good_environment),
                 std::invalid_argument);
}

TEST_F(writer_v1_test, pmc_event_with_event_writes_the_sample_of_the_client)
{
    register_everything();
    types::pmc_event_data_t pmc_event;
    pmc_event.event            = make_event("category");
    pmc_event.value            = 1.5;
    pmc_event.sample.timestamp = 500;
    pmc_event.sample.extdata   = "{\"a\":1}";
    pmc_event.sample.track     = {
            .name = track_name, .node_id = node_id, .process_id = pid, .thread_id = tid
    };

    const InSequence sequence;
    EXPECT_CALL(m_db, run_row(stmt("BEGIN"), IsEmpty()));
    EXPECT_CALL(m_db, run_row(stmt("rocpd_string"), _));
    EXPECT_CALL(m_db, run_row(stmt("rocpd_event"), _));
    EXPECT_CALL(
        m_db,
        run_row(stmt("rocpd_pmc_event"),
                ElementsAre(number(0), number(0), number(0), value_t{ 1.5 }, no_json)));
    EXPECT_CALL(
        m_db,
        run_row(stmt("rocpd_sample"),
                ElementsAre(
                    number(0), number(0), number(500), number(0), text("{\"a\":1}"))));
    EXPECT_CALL(m_db, run_row(stmt("COMMIT"), IsEmpty()));
    m_writer->insert_pmc_event_data(pmc_event, { .name = "pmc", .agent_id = gpu_0 });
}

TEST_F(writer_v1_test, pmc_event_with_unregistered_reference_is_rejected)
{
    register_everything();
    types::pmc_event_data_t pmc_event;
    EXPECT_THROW(m_writer->insert_pmc_event_data(pmc_event,
                                                 { .name = "other", .agent_id = gpu_0 }),
                 std::runtime_error);
    pmc_event.event             = make_event("category");
    pmc_event.sample.track.name = "not registered";
    EXPECT_THROW(
        m_writer->insert_pmc_event_data(pmc_event, { .name = "pmc", .agent_id = gpu_0 }),
        std::runtime_error);
}

TEST_F(writer_v1_test, bad_pmc_event_is_rejected_before_the_transaction)
{
    register_everything();
    types::pmc_event_data_t event;
    event.value = 1.0;
    event.event = make_event("");
    EXPECT_THROW(
        m_writer->insert_pmc_event_data(event, { .name = "pmc", .agent_id = gpu_0 }),
        std::invalid_argument);
}

TEST_F(writer_v1_test, kernel_dispatch_binds_every_column)
{
    register_everything();
    types::kernel_dispatch_data_t dispatch;
    dispatch.dispatch_id          = 1;
    dispatch.start_timestamp      = 2;
    dispatch.end_timestamp        = 3;
    dispatch.kernel_symbol_id     = symbol_id;
    dispatch.code_object_id       = object_id;
    dispatch.private_segment_size = 4;
    dispatch.group_segment_size   = 5;
    dispatch.workgroup_size_x     = 6;
    dispatch.workgroup_size_y     = 7;
    dispatch.workgroup_size_z     = 8;
    dispatch.grid_size_x          = 9;
    dispatch.grid_size_y          = 10;
    dispatch.grid_size_z          = 11;

    const std::vector<value_t> expected{ number(0),  number(node_id),
                                         number(0),  number(0),
                                         number(0),  number(symbol_id),
                                         number(1),  number(0),
                                         number(0),  number(2),
                                         number(3),  number(4),
                                         number(5),  number(6),
                                         number(7),  number(8),
                                         number(9),  number(10),
                                         number(11), null,
                                         null,       no_json };
    const InSequence           sequence;
    EXPECT_CALL(m_db, run_row(stmt("BEGIN"), IsEmpty()));
    EXPECT_CALL(m_db, run_row(stmt("rocpd_kernel_dispatch"), expected));
    EXPECT_CALL(m_db, run_row(stmt("COMMIT"), IsEmpty()));
    m_writer->insert_kernel_dispatch_data(dispatch, make_environment());
}

TEST_F(writer_v1_test, kernel_dispatch_requires_agent_queue_and_stream)
{
    register_everything();
    types::kernel_dispatch_data_t dispatch;
    dispatch.kernel_symbol_id = symbol_id;
    dispatch.code_object_id   = object_id;

    auto environment     = make_environment();
    environment.agent_id = std::nullopt;
    EXPECT_THROW(m_writer->insert_kernel_dispatch_data(dispatch, environment),
                 std::invalid_argument);
    environment          = make_environment();
    environment.queue_id = std::nullopt;
    EXPECT_THROW(m_writer->insert_kernel_dispatch_data(dispatch, environment),
                 std::invalid_argument);
    environment           = make_environment();
    environment.stream_id = std::nullopt;
    EXPECT_THROW(m_writer->insert_kernel_dispatch_data(dispatch, environment),
                 std::invalid_argument);

    dispatch.kernel_symbol_id = 999;
    EXPECT_THROW(m_writer->insert_kernel_dispatch_data(dispatch, make_environment()),
                 std::runtime_error);
}

TEST_F(writer_v1_test, memory_copy_binds_every_column)
{
    register_everything();
    types::memory_copy_data_t copy;
    copy.start_timestamp = 1;
    copy.end_timestamp   = 2;
    copy.dst_agent_id    = gpu_0;
    copy.dst_address     = 3;
    copy.src_address     = 4;
    copy.size            = 5;
    copy.name            = "copy";
    copy.region_name     = "copy";  // the same string is stored once

    types::trace_environment_t environment;
    environment.node_id    = node_id;
    environment.process_id = pid;

    const std::vector<value_t> expected{
        number(0), number(node_id), number(0), null,      number(1),
        number(2), number(1),       number(0), number(3), null,
        number(4), number(5),       null,      null,      number(1),
        null,      no_json
    };
    const InSequence sequence;
    EXPECT_CALL(m_db, run_row(stmt("BEGIN"), IsEmpty()));
    EXPECT_CALL(m_db,
                run_row(stmt("rocpd_string"), ElementsAre(number(1), text("copy"))));
    EXPECT_CALL(m_db, run_row(stmt("rocpd_memory_copy"), expected));
    EXPECT_CALL(m_db, run_row(stmt("COMMIT"), IsEmpty()));
    m_writer->insert_memory_copy_data(copy, environment);
}

TEST_F(writer_v1_test, sample_track_without_thread_is_rejected)
{
    register_everything();
    types::memory_copy_data_t copy;
    copy.name  = "copy";
    copy.event = make_event("category");

    auto environment       = make_environment();
    environment.track_name = track_name;
    environment.thread_id  = std::nullopt;
    EXPECT_THROW(m_writer->insert_memory_copy_data(copy, environment),
                 std::invalid_argument);

    copy.event = std::nullopt;
    EXPECT_THROW(m_writer->insert_memory_copy_data(copy, environment),
                 std::invalid_argument);
    EXPECT_THROW(m_writer->insert_memory_alloc_data(make_alloc(), environment),
                 std::invalid_argument);
}

TEST_F(writer_v1_test, memory_alloc_binds_every_column)
{
    register_everything();
    types::memory_alloc_data_t alloc;
    alloc.type            = "ALLOC";
    alloc.level           = "REAL";
    alloc.start_timestamp = 1;
    alloc.end_timestamp   = 2;
    alloc.address         = 3;
    alloc.size            = 4;

    const std::vector<value_t> expected{
        number(0),     number(node_id), number(0), number(0), number(0),
        text("ALLOC"), text("REAL"),    number(1), number(2), number(3),
        number(4),     number(0),       number(0), null,      no_json
    };
    const InSequence sequence;
    EXPECT_CALL(m_db, run_row(stmt("BEGIN"), IsEmpty()));
    EXPECT_CALL(m_db, run_row(stmt("rocpd_memory_allocate"), expected));
    EXPECT_CALL(m_db, run_row(stmt("COMMIT"), IsEmpty()));
    m_writer->insert_memory_alloc_data(alloc, make_environment());
}

TEST_F(writer_v1_test, zero_and_64_bit_integers_keep_all_their_bits)
{
    register_everything();
    auto alloc            = make_alloc();
    alloc.start_timestamp = 0;
    alloc.end_timestamp   = std::numeric_limits<std::int64_t>::max();
    alloc.address         = std::numeric_limits<std::uint64_t>::max();
    alloc.size            = std::uint64_t{ 1 } << 63U;  // only the top bit

    // SQLite integers are signed, so UINT64_MAX is stored as -1 and 2^63 as INT64_MIN.
    // The bits are the same.
    const std::vector<value_t> expected{ number(0),
                                         number(node_id),
                                         number(0),
                                         number(0),
                                         number(0),
                                         null,
                                         null,
                                         number(0),
                                         number(std::numeric_limits<std::int64_t>::max()),
                                         number(-1),
                                         number(std::numeric_limits<std::int64_t>::min()),
                                         number(0),
                                         number(0),
                                         null,
                                         no_json };
    const InSequence           sequence;
    EXPECT_CALL(m_db, run_row(stmt("BEGIN"), IsEmpty()));
    EXPECT_CALL(m_db, run_row(stmt("rocpd_memory_allocate"), expected));
    EXPECT_CALL(m_db, run_row(stmt("COMMIT"), IsEmpty()));
    m_writer->insert_memory_alloc_data(alloc, make_environment());
}

TEST_F(writer_v1_test, negative_zero_and_fractional_counter_values_are_kept)
{
    register_everything();
    for(const double value : { -42.0, 0.0, 3.14159 })
    {
        types::pmc_event_data_t pmc_event;
        pmc_event.value = value;

        const InSequence sequence;
        EXPECT_CALL(m_db, run_row(stmt("BEGIN"), IsEmpty()));
        EXPECT_CALL(m_db,
                    run_row(stmt("rocpd_pmc_event"),
                            ElementsAre(_, null, number(0), value_t{ value }, no_json)));
        EXPECT_CALL(m_db, run_row(stmt("COMMIT"), IsEmpty()));
        m_writer->insert_pmc_event_data(pmc_event, { .name = "pmc", .agent_id = gpu_0 });
    }
}

TEST_F(writer_v1_test, bad_memory_alloc_type_or_level_is_rolled_back)
{
    register_everything();
    types::memory_alloc_data_t bad_type;
    bad_type.type = "BORROW";
    types::memory_alloc_data_t bad_level;
    bad_level.level = "IMAGINARY";

    for(const auto& alloc : { bad_type, bad_level })
    {
        const InSequence sequence;
        EXPECT_CALL(m_db, run_row(stmt("BEGIN"), IsEmpty()));
        EXPECT_CALL(m_db, run_row(stmt("ROLLBACK"), IsEmpty()));
        EXPECT_THROW(m_writer->insert_memory_alloc_data(alloc, make_environment()),
                     std::invalid_argument);
    }
}

TEST_F(writer_v1_test, environment_ids_are_checked_on_every_insert)
{
    register_everything();  // from here on the strict mock allows no call at all
    check_environment_ids(
        [&](const auto& env) { m_writer->insert_region_data(make_region(), env); },
        { "node", "process", "thread" },
        {});
    check_environment_ids(
        [&](const auto& env) {
            m_writer->insert_kernel_dispatch_data(make_dispatch(), env);
        },
        { "node", "process", "thread", "agent", "queue", "stream" },
        {});
    check_environment_ids(
        [&](const auto& env) { m_writer->insert_memory_copy_data(make_copy(), env); },
        { "node", "process" },
        { "thread", "queue", "stream" });
    check_environment_ids(
        [&](const auto& env) { m_writer->insert_memory_alloc_data(make_alloc(), env); },
        { "node", "process" },
        { "thread", "agent", "queue", "stream" });
}

TEST_F(writer_v1_test, memory_copy_with_unregistered_agent_is_rejected)
{
    register_everything();
    auto source         = make_copy();
    source.src_agent_id = { .agent_type = "GPU", .type_index = unknown };
    EXPECT_THROW(m_writer->insert_memory_copy_data(source, make_environment()),
                 std::runtime_error);
    auto target         = make_copy();
    target.dst_agent_id = { .agent_type = "GPU", .type_index = unknown };
    EXPECT_THROW(m_writer->insert_memory_copy_data(target, make_environment()),
                 std::runtime_error);
}

TEST_F(writer_v1_test, empty_required_texts_are_rejected_on_every_insert)
{
    register_everything();  // from here on the strict mock allows no call at all
    const auto environment = make_environment();

    const auto region = [&](const auto& change) {
        return [&, change] {
            auto data = make_region();
            change(data);
            m_writer->insert_region_data(data, environment);
        };
    };
    const auto pmc_event = [&](const auto& change) {
        return [&, change] {
            types::pmc_event_data_t data;
            data.event        = make_event("category");
            data.sample.track = { .name       = track_name,
                                  .node_id    = node_id,
                                  .process_id = pid,
                                  .thread_id  = tid };
            change(data);
            m_writer->insert_pmc_event_data(data, { .name = "pmc", .agent_id = gpu_0 });
        };
    };
    const auto dispatch = [&](const auto& change) {
        return [&, change] {
            auto data = make_dispatch();
            change(data);
            m_writer->insert_kernel_dispatch_data(data, environment);
        };
    };
    const auto copy = [&](const auto& change) {
        return [&, change] {
            auto data = make_copy();
            change(data);
            m_writer->insert_memory_copy_data(data, environment);
        };
    };
    const auto alloc = [&](const auto& change) {
        return [&, change] {
            auto data = make_alloc();
            change(data);
            m_writer->insert_memory_alloc_data(data, environment);
        };
    };
    const auto bad_event = [](auto& data) { data.event = make_event(""); };
    const auto with_arg  = [](const types::arg_data_t& arg) {
        return [arg](types::region_data_t& data) {
            data.event = make_event("category");
            data.args  = { arg };
        };
    };

    expect_each_throws<std::invalid_argument>({
        { .name = "region name", .run = region([](auto& data) { data.name = ""; }) },
        { .name = "region event category", .run = region(bad_event) },
        { .name = "arg type", .run = region(with_arg({ .type = "", .name = "n" })) },
        { .name = "arg name", .run = region(with_arg({ .type = "int", .name = "" })) },
        { .name = "pmc event category", .run = pmc_event(bad_event) },
        { .name = "dispatch name", .run = dispatch([](auto& data) { data.name = ""; }) },
        { .name = "dispatch event category", .run = dispatch(bad_event) },
        { .name = "copy name", .run = copy([](auto& data) { data.name = ""; }) },
        { .name = "copy region name",
          .run  = copy([](auto& data) { data.region_name = ""; }) },
        { .name = "copy event category", .run = copy(bad_event) },
        { .name = "alloc event category", .run = alloc(bad_event) },
    });
}

TEST_F(writer_v1_test, dispatch_copy_and_alloc_with_event_and_track_add_a_sample)
{
    register_everything();
    EXPECT_CALL(m_db, run_row(stmt("rocpd_string"), _));
    m_writer->register_string("copy");  // so the inserts below write no string

    auto environment       = make_environment();
    environment.track_name = track_name;
    auto dispatch          = make_dispatch();
    auto copy              = make_copy();
    auto alloc             = make_alloc();
    dispatch.event.emplace();
    copy.event.emplace();
    alloc.event.emplace();

    const InSequence sequence;
    expect_insert_with_sample("rocpd_kernel_dispatch", 300);
    m_writer->insert_kernel_dispatch_data(dispatch, environment);
    expect_insert_with_sample("rocpd_memory_copy", 400);
    m_writer->insert_memory_copy_data(copy, environment);
    expect_insert_with_sample("rocpd_memory_allocate", 500);
    m_writer->insert_memory_alloc_data(alloc, environment);
}

TEST_F(writer_v1_test, insert_failing_at_any_row_is_rolled_back_and_can_be_repeated)
{
    register_everything();
    auto region            = make_region();
    region.event           = make_event("category");
    region.args            = { { .type = "int", .name = "n" } };
    auto environment       = make_environment();
    environment.track_name = track_name;

    // Two strings, event, region, arg, sample.
    constexpr std::int32_t row_count = 6;
    for(std::int32_t failing_row = 1; failing_row <= row_count; ++failing_row)
    {
        const InSequence sequence;
        EXPECT_CALL(m_db, run_row(stmt("BEGIN"), IsEmpty()));
        if(failing_row > 1) EXPECT_CALL(m_db, run_row(_, _)).Times(failing_row - 1);
        EXPECT_CALL(m_db, run_row(_, _)).WillOnce(Throw(std::runtime_error{ "forced" }));
        EXPECT_CALL(m_db, run_row(stmt("ROLLBACK"), IsEmpty()));
        EXPECT_THROW(m_writer->insert_region_data(region, environment),
                     std::runtime_error)
            << failing_row;
        ASSERT_TRUE(Mock::VerifyAndClearExpectations(&m_db)) << failing_row;
    }

    // Nothing of the failed attempts is remembered: both strings are written again.
    const InSequence sequence;
    EXPECT_CALL(m_db, run_row(stmt("BEGIN"), IsEmpty()));
    EXPECT_CALL(m_db, run_row(stmt("rocpd_string"), _)).Times(2);
    EXPECT_CALL(m_db, run_row(_, _)).Times(row_count - 2);
    EXPECT_CALL(m_db, run_row(stmt("COMMIT"), IsEmpty()));
    m_writer->insert_region_data(region, environment);
}

TEST_F(writer_v1_test, call_stack_json_keeps_frame_order_and_extdata)
{
    register_everything();

    types::program_counter_info_t top;
    top.function = "foo";
    top.extdata  = "{\"pc\":1}";
    types::program_counter_info_t bottom;
    bottom.function = "bar";
    bottom.extdata  = "";

    auto  region     = make_region();
    auto& event      = region.event.emplace();
    event.call_stack = { { .program_counter = top, .extdata = "{\"frame\":2}" },
                         { .program_counter = bottom, .extdata = "" } };

    // Empty text is left out.
    const std::string expected =
        R"({"frames":[{"extdata":"{\"frame\":2}",)"
        R"("program_counter":{"extdata":"{\"pc\":1}","function":"foo"}},)"
        R"({"program_counter":{"function":"bar"}}]})";
    EXPECT_CALL(m_db, run_row(stmt("BEGIN"), IsEmpty()));
    EXPECT_CALL(m_db, run_row(stmt("COMMIT"), IsEmpty()));
    EXPECT_CALL(m_db, run_row(stmt("rocpd_string"), _));
    EXPECT_CALL(m_db, run_row(stmt("rocpd_region"), _));
    EXPECT_CALL(
        m_db,
        run_row(stmt("rocpd_event"),
                ElementsAre(_, null, null, null, null, text(expected), _, no_json)));
    m_writer->insert_region_data(region, make_environment());
}

TEST_F(writer_v1_test, line_info_json_preserves_source_line_positions)
{
    register_everything();

    types::source_code_info_t source;
    source.filename                   = "a.cpp";
    source.starting_line_number       = 100;
    source.source_code_lines          = { "a", "", "b" };
    source.assembly_instruction_lines = { "s_nop 0", "s_endpgm" };
    source.extdata                    = "{\"k\":1}";
    types::program_counter_info_t location;
    location.function = "main";

    types::source_code_info_t all_empty;
    all_empty.filename                   = "";
    all_empty.source_code_lines          = { "" };
    all_empty.assembly_instruction_lines = { "" };

    auto  region         = make_region();
    auto& event          = region.event.emplace();
    event.line_info_list = {
        { .source_code     = source,
          .program_counter = location,
          .address_range   = types::address_range_info_t{ .address_base = 1,
                                                          .address_low  = 2,
                                                          .address_high = 3 } },
        { .source_code = all_empty },
    };

    const std::string expected =
        R"({"entries":[{"address_range":{"address_base":1,"address_high":3,)"
        R"("address_low":2,"extdata":"{}"},)"
        R"("program_counter":{"extdata":"{}","function":"main"},)"
        R"("source_code":{"assembly_instruction_lines":["s_nop 0","s_endpgm"],)"
        R"("extdata":"{\"k\":1}","filename":"a.cpp","source_code_lines":["a","","b"],)"
        R"("starting_line_number":100}},{"source_code":{"extdata":"{}","source_code_lines":[""]}}]})";
    EXPECT_CALL(m_db, run_row(stmt("BEGIN"), IsEmpty()));
    EXPECT_CALL(m_db, run_row(stmt("COMMIT"), IsEmpty()));
    EXPECT_CALL(m_db, run_row(stmt("rocpd_string"), _));
    EXPECT_CALL(m_db, run_row(stmt("rocpd_region"), _));
    EXPECT_CALL(
        m_db,
        run_row(stmt("rocpd_event"),
                ElementsAre(_, null, null, null, null, _, text(expected), no_json)));
    m_writer->insert_region_data(region, make_environment());
}

// -------------------------------------- Flush --------------------------------------

TEST_F(writer_v1_test, flush_writes_the_file_once_and_ends_the_writer)
{
    EXPECT_CALL(m_db, backup_to(StrEq(m_path))).Times(1);
    m_writer->flush_in_memory_data_to_disk();

    EXPECT_THROW(m_writer->flush_in_memory_data_to_disk(), std::runtime_error);
    EXPECT_THROW(m_writer->register_string("late"), std::runtime_error);
    EXPECT_THROW(
        m_writer->register_node_info({ .node_id = 1, .hash = 1, .machine_id = "m" }),
        std::runtime_error);
    EXPECT_THROW(m_writer->insert_region_data(make_region(), make_environment()),
                 std::runtime_error);
}

TEST_F(writer_v1_test, every_call_after_the_flush_throws)
{
    register_everything();
    EXPECT_CALL(m_db, backup_to(_));
    m_writer->flush_in_memory_data_to_disk();

    auto&      writer      = *m_writer;
    const auto environment = make_environment();
    expect_each_throws<std::runtime_error>({
        { .name = "node",
          .run  = [&] { writer.register_node_info({ .machine_id = "m" }); } },
        { .name = "process",
          .run  = [&] { writer.register_process_info({ .node_id = node_id }); } },
        // Already registered: without the check these would return silently.
        { .name = "agent",
          .run  = [&] { writer.register_agent_info({ .unique_id = gpu_0 }); } },
        { .name = "pmc",
          .run =
              [&] {
                  writer.register_pmc_info(
                      { .unique_id = { .name = "pmc", .agent_id = gpu_0 },
                        .symbol    = "pmc" });
              } },
        { .name = "thread",
          .run  = [&] { writer.register_thread_info({ .thread_id = tid }); } },
        { .name = "stream",
          .run  = [&] { writer.register_stream_info({ .stream_id = stream_id }); } },
        { .name = "queue",
          .run  = [&] { writer.register_queue_info({ .queue_id = queue_id }); } },
        { .name = "code object",
          .run  = [&] { writer.register_code_object_info({ .id = object_id }); } },
        { .name = "kernel symbol",
          .run  = [&] { writer.register_kernel_symbol_info({ .id = symbol_id }); } },
        { .name = "track",
          .run =
              [&] {
                  writer.register_track_info({ .name       = track_name,
                                               .node_id    = node_id,
                                               .process_id = pid,
                                               .thread_id  = tid });
              } },
        { .name = "string", .run = [&] { writer.register_string(track_name); } },
        { .name = "region",
          .run  = [&] { writer.insert_region_data(make_region(), environment); } },
        { .name = "pmc event",
          .run =
              [&] {
                  writer.insert_pmc_event_data({}, { .name = "pmc", .agent_id = gpu_0 });
              } },
        { .name = "dispatch",
          .run =
              [&] { writer.insert_kernel_dispatch_data(make_dispatch(), environment); } },
        { .name = "copy",
          .run  = [&] { writer.insert_memory_copy_data(make_copy(), environment); } },
        { .name = "alloc",
          .run  = [&] { writer.insert_memory_alloc_data(make_alloc(), environment); } },
    });
}

TEST_F(writer_v1_test, failed_flush_can_be_repeated)
{
    EXPECT_CALL(m_db, backup_to(StrEq(m_path)))
        .WillOnce(Throw(std::runtime_error{ "forced" }))
        .WillOnce([](const auto&) {});
    EXPECT_THROW(m_writer->flush_in_memory_data_to_disk(), std::runtime_error);
    m_writer->flush_in_memory_data_to_disk();
}

TEST_F(writer_v1_test, flush_preserves_an_intervening_file_and_can_retry)
{
    // One row: after the failed flush the writer still knows the string.
    EXPECT_CALL(m_db, run_row(stmt("rocpd_string"), ElementsAre(_, text("retained"))));
    m_writer->register_string("retained");

    const std::string sentinel{ "existing contents" };
    std::ofstream{ m_path } << sentinel;

    // The database refuses to replace a file. The writer must leave that file alone.
    EXPECT_CALL(m_db, backup_to(StrEq(m_path)))
        .WillOnce(Throw(std::runtime_error{ "file exists" }))
        .WillOnce([](const auto&) {});
    EXPECT_THROW(m_writer->flush_in_memory_data_to_disk(), std::runtime_error);

    std::ifstream existing{ m_path };
    EXPECT_EQ(std::string(std::istreambuf_iterator<char>{ existing }, {}), sentinel);
    existing.close();
    ASSERT_TRUE(std::filesystem::remove(m_path));

    m_writer->register_string("retained");
    m_writer->flush_in_memory_data_to_disk();
}

}  // namespace
