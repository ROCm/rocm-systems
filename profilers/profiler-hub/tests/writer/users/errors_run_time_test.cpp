// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The errors that a user sees when the program runs: which call, which exception type and
// which message. Each test names the case, and the comment above it says what the user
// did wrong. The tests that run with both API versions are typed tests (API v1, API v2).
// The ones that only one version has follow them.
//
// Compile-time errors are in compile_errors/.
//
// A call that is not an error today:
//   - an insert or a register call after flush_in_memory_data_to_disk() is accepted and
//     the record never reaches the file (requirement R6 in
//     requirements-writer-calls.md at the workspace root, outside the repo)
//   - a writer that is destroyed without a flush leaves no file and throws nothing

#include "users_check.hpp"

#include <profiler-hub/cpp/writer/writer_v1.hpp>
#include <profiler-hub/cpp/writer/writer_v2.hpp>

#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <typeinfo>

namespace
{

using namespace profiler_hub;

constexpr const char* k_uuid = "u";

// The call throws `Error`, and what() has `message` in it.
template <typename Error, typename Call>
void
expect_error(Call&& call, std::string_view message)
{
    try
    {
        call();
        ADD_FAILURE() << "no error. Expected: " << message;
    } catch(const std::exception& error)
    {
        EXPECT_EQ(std::string{ typeid(error).name() }, typeid(Error).name())
            << "what(): " << error.what();
        EXPECT_NE(std::string_view{ error.what() }.find(message), std::string_view::npos)
            << "expected: " << message << "\nwhat(): " << error.what();
    }
}

// The API versions the typed tests run with.
struct api1
{
    using writer                              = writer_t<api_version::v1>;
    static constexpr auto        version      = api_version::v1;
    static constexpr auto        other        = api_version::v2;
    static constexpr const char* name         = "api_v1";
    static constexpr const char* schema       = "3.0.4";
    static constexpr const char* other_schema = "3.1.1";
};

struct api2
{
    using writer                              = writer_t<api_version::v2>;
    static constexpr auto        version      = api_version::v2;
    static constexpr auto        other        = api_version::v1;
    static constexpr const char* name         = "api_v2";
    static constexpr const char* schema       = "3.1.1";
    static constexpr const char* other_schema = "3.0.4";
};

struct api_name
{
    template <typename Api>
    static std::string GetName(int)
    {
        return Api::name;
    }
};

// A writer with a node, a process, a thread, a GPU and a track registered.
template <typename Api>
class run_time_errors : public users::trace_file_test
{
protected:
    using writer_type = typename Api::writer;
    using env_type    = typename writer_type::trace_environment_t;

    void start()
    {
        m_writer = std::make_unique<writer_type>(
            std::make_unique<storage_t>(path(), k_uuid, Api::version));

        api::common::node_info_t node;
        node.node_id    = 1;
        node.hash       = 1;
        node.machine_id = "machine";
        m_writer->register_node_info(node);

        api::common::process_info_t process;
        process.pid     = 100;
        process.node_id = 1;
        m_writer->register_process_info(process);

        api::common::thread_info_t thread;
        thread.thread_id  = 200;
        thread.node_id    = 1;
        thread.process_id = 100;
        m_writer->register_thread_info(thread);

        m_gpu.unique_id  = { "GPU", 0 };
        m_gpu.node_id    = 1;
        m_gpu.process_id = 100;
        m_writer->register_agent_info(m_gpu);

        api::common::track_info_t track;
        track.name       = "track";
        track.node_id    = 1;
        track.process_id = 100;
        track.thread_id  = 200;
        m_writer->register_track_info(track);

        m_env.node_id    = 1;
        m_env.process_id = 100;
        m_env.thread_id  = 200;
        m_env.agent_id   = m_gpu.unique_id;
        m_env.track_name = "track";
    }

    void TearDown() override
    {
        m_writer.reset();
        users::trace_file_test::TearDown();
    }

    writer_type& writer() { return *m_writer; }
    env_type&    env() { return m_env; }

    // A region with a name. It is accepted when the context is registered.
    static typename writer_type::region_data_t named_region()
    {
        typename writer_type::region_data_t data;
        data.name = "region";
        return data;
    }

    // A counter of the GPU. It is accepted when the context is registered.
    [[nodiscard]] typename writer_type::pmc_info_t counter() const
    {
        typename writer_type::pmc_info_t pmc;
        pmc.unique_id.name     = "C";
        pmc.unique_id.agent_id = m_gpu.unique_id;
        pmc.symbol             = "C";
        pmc.node_id            = 1;
        pmc.process_id         = 100;
        return pmc;
    }

    std::unique_ptr<writer_type> m_writer;
    env_type                     m_env;
    api::common::agent_info_t    m_gpu;
};

using api_versions = ::testing::Types<api1, api2>;
TYPED_TEST_SUITE(run_time_errors, api_versions, api_name);

// ---- making the writer -------------------------------------------------------------

// The path holds a file that is not a trace. The file is not changed.
TYPED_TEST(run_time_errors, a_path_of_a_file_that_is_not_a_database)
{
    std::ofstream{ this->path() } << "keep me";
    expect_error<std::runtime_error>(
        [&] {
            typename TypeParam::writer writer{ std::make_unique<storage_t>(
                this->path(), k_uuid, TypeParam::version) };
        },
        "file is not a database");
    EXPECT_EQ(std::filesystem::file_size(this->path()), 7U);
}

// No error: a path that holds a trace of an earlier writer is opened again.
TYPED_TEST(run_time_errors, a_path_of_a_trace_that_exists)
{
    {
        typename TypeParam::writer first{ std::make_unique<storage_t>(
            this->path(), k_uuid, TypeParam::version) };
    }
    EXPECT_NO_THROW((typename TypeParam::writer{
        std::make_unique<storage_t>(this->path(), k_uuid, TypeParam::version) }));
}

// The path is a directory.
TYPED_TEST(run_time_errors, a_path_that_is_a_directory)
{
    std::filesystem::create_directories(this->path());
    expect_error<std::runtime_error>(
        [&] {
            typename TypeParam::writer writer{ std::make_unique<storage_t>(
                this->path(), k_uuid, TypeParam::version) };
        },
        "unable to open database file");
    std::filesystem::remove_all(this->path());
}

// The uuid is part of the name of every table, so it is letters, digits and underscores.
TYPED_TEST(run_time_errors, a_uuid_with_a_hyphen)
{
    expect_error<std::runtime_error>(
        [&] {
            typename TypeParam::writer writer{ std::make_unique<storage_t>(
                this->path(), "my-run", TypeParam::version) };
        },
        "syntax error");
}

// The storage was made for the other API version.
TYPED_TEST(run_time_errors, a_storage_of_the_other_api_version)
{
    auto storage = std::make_unique<storage_t>(this->path(), k_uuid, TypeParam::other);
    expect_error<std::invalid_argument>(
        [&] { typename TypeParam::writer writer{ std::move(storage) }; },
        std::string{ "writes schema " } + TypeParam::schema + ", got schema " +
            TypeParam::other_schema);
}

// The storage is a null pointer.
TYPED_TEST(run_time_errors, a_null_storage)
{
    expect_error<std::invalid_argument>(
        [&] { typename TypeParam::writer writer{ std::unique_ptr<storage_t>{} }; },
        "Provided pointer to a non-existing storage!");
}

// ---- registering the context -------------------------------------------------------

// A process of a node that was not registered.
TYPED_TEST(run_time_errors, a_process_of_an_unregistered_node)
{
    this->start();
    api::common::process_info_t process;
    process.pid     = 101;
    process.node_id = 99;
    expect_error<std::runtime_error>(
        [&] { this->writer().register_process_info(process); },
        "Node not registered: node_id: 99");
}

// A thread of a process that was not registered.
TYPED_TEST(run_time_errors, a_thread_of_an_unregistered_process)
{
    this->start();
    api::common::thread_info_t thread;
    thread.thread_id  = 201;
    thread.node_id    = 1;
    thread.process_id = 99;
    expect_error<std::runtime_error>([&] { this->writer().register_thread_info(thread); },
                                     "Process not registered: pid: 99");
}

// A node with the hash of another node. The error is the one of SQLite.
TYPED_TEST(run_time_errors, a_node_with_the_hash_of_another_node)
{
    this->start();
    api::common::node_info_t node;
    node.node_id    = 2;
    node.hash       = 1;
    node.machine_id = "machine-2";
    expect_error<std::runtime_error>([&] { this->writer().register_node_info(node); },
                                     "UNIQUE constraint failed: rocpd_info_node_u.hash");
}

// A node without a machine_id. The error is the one of SQLite.
TYPED_TEST(run_time_errors, a_node_without_a_machine_id)
{
    this->start();
    api::common::node_info_t node;
    node.node_id = 2;
    node.hash    = 2;
    expect_error<std::runtime_error>(
        [&] { this->writer().register_node_info(node); },
        "NOT NULL constraint failed: rocpd_info_node_u.machine_id");
}

// An agent type that is not CPU, GPU or NIC.
TYPED_TEST(run_time_errors, an_agent_of_an_unknown_type)
{
    this->start();
    api::common::agent_info_t agent;
    agent.unique_id  = { "TPU", 0 };
    agent.node_id    = 1;
    agent.process_id = 100;
    expect_error<std::invalid_argument>(
        [&] { this->writer().register_agent_info(agent); }, "Invalid agent type: TPU");
}

// A track of a thread that was not registered.
TYPED_TEST(run_time_errors, a_track_of_an_unregistered_thread)
{
    this->start();
    api::common::track_info_t track;
    track.name       = "other";
    track.node_id    = 1;
    track.process_id = 100;
    track.thread_id  = 99;
    expect_error<std::runtime_error>([&] { this->writer().register_track_info(track); },
                                     "Thread not registered: thread_id: 99");
}

// A code object of an agent that was not registered.
TYPED_TEST(run_time_errors, a_code_object_of_an_unregistered_agent)
{
    this->start();
    api::common::code_object_info_t code_object;
    code_object.id         = 1;
    code_object.node_id    = 1;
    code_object.process_id = 100;
    code_object.agent_id   = api::common::agent_unique_id_t{ "GPU", 9 };
    expect_error<std::runtime_error>(
        [&] { this->writer().register_code_object_info(code_object); },
        "Agent not registered: agent_id: agent_type=GPU, type_index=9");
}

// A kernel symbol of a code object that was not registered.
TYPED_TEST(run_time_errors, a_kernel_symbol_of_an_unregistered_code_object)
{
    this->start();
    api::common::kernel_symbol_info_t symbol;
    symbol.id          = 1;
    symbol.node_id     = 1;
    symbol.process_id  = 100;
    symbol.code_obj_id = 9;
    expect_error<std::runtime_error>(
        [&] { this->writer().register_kernel_symbol_info(symbol); },
        "Code object not registered: code_obj_id: 9");
}

// An empty string.
TYPED_TEST(run_time_errors, an_empty_string)
{
    this->start();
    expect_error<std::runtime_error>([&] { this->writer().register_string(""); },
                                     "Trying to register empty string");
}

// ---- registering a counter ---------------------------------------------------------

// A counter of a target arch that is not CPU, GPU or NIC.
TYPED_TEST(run_time_errors, a_counter_of_an_unknown_target_arch)
{
    this->start();
    auto pmc        = this->counter();
    pmc.target_arch = "TPU";
    expect_error<std::invalid_argument>([&] { this->writer().register_pmc_info(pmc); },
                                        "Invalid PMC target_arch: TPU");
}

// A counter of an agent that was not registered.
TYPED_TEST(run_time_errors, a_counter_of_an_unregistered_agent)
{
    this->start();
    auto pmc               = this->counter();
    pmc.unique_id.agent_id = api::common::agent_unique_id_t{ "GPU", 9 };
    expect_error<std::runtime_error>(
        [&] { this->writer().register_pmc_info(pmc); },
        "Agent not registered: agent_id: agent_type=GPU, type_index=9");
}

// A counter without a symbol. The error is the one of SQLite.
TYPED_TEST(run_time_errors, a_counter_without_a_symbol)
{
    this->start();
    auto pmc   = this->counter();
    pmc.symbol = {};
    expect_error<std::runtime_error>(
        [&] { this->writer().register_pmc_info(pmc); },
        "NOT NULL constraint failed: rocpd_info_pmc_u.symbol");
}

// A counter with a value type that is not ABS, ACCUM or RELATIVE.
TYPED_TEST(run_time_errors, a_counter_of_an_unknown_value_type)
{
    this->start();
    auto pmc       = this->counter();
    pmc.value_type = "MAYBE";
    expect_error<std::runtime_error>([&] { this->writer().register_pmc_info(pmc); },
                                     "CHECK constraint failed: value_type");
}

// ---- inserting a region ------------------------------------------------------------

// A region without a name.
TYPED_TEST(run_time_errors, a_region_without_a_name)
{
    this->start();
    auto region = this->named_region();
    region.name = {};
    expect_error<std::runtime_error>(
        [&] { this->writer().insert_region_data(region, this->env()); },
        "Primary key not found for key");
}

// A region on a thread that was not registered.
TYPED_TEST(run_time_errors, a_region_of_an_unregistered_thread)
{
    this->start();
    this->env().thread_id = 99;
    expect_error<std::runtime_error>(
        [&] { this->writer().insert_region_data(this->named_region(), this->env()); },
        "Thread not registered: thread_id: 99");
}

// An environment without a node.
TYPED_TEST(run_time_errors, a_region_with_an_environment_without_a_node)
{
    this->start();
    this->env().node_id.reset();
    expect_error<std::runtime_error>(
        [&] { this->writer().insert_region_data(this->named_region(), this->env()); },
        "Node not registered: node_id: [NULL]");
}

// Arguments without an event. An event correlates the arguments with the region.
TYPED_TEST(run_time_errors, arguments_without_an_event)
{
    this->start();
    auto                    region = this->named_region();
    api::common::arg_data_t arg;
    arg.type = "int";
    arg.name = "a";
    region.args.push_back(arg);
    expect_error<std::runtime_error>(
        [&] { this->writer().insert_region_data(region, this->env()); },
        "Writing args require providing event data for correlation");
}

// An argument without a type or a name.
TYPED_TEST(run_time_errors, an_argument_without_a_type)
{
    this->start();
    auto region = this->named_region();
    region.event.emplace();
    api::common::arg_data_t arg;
    arg.name = "a";
    region.args.push_back(arg);
    expect_error<std::runtime_error>(
        [&] { this->writer().insert_region_data(region, this->env()); },
        "Type or name is empty for Arg Data");
}

// An event needs a sample on a track, and the track was not registered.
TYPED_TEST(run_time_errors, a_region_with_an_event_on_an_unregistered_track)
{
    this->start();
    auto region = this->named_region();
    region.event.emplace();
    this->env().track_name = "never-registered";
    expect_error<std::runtime_error>(
        [&] { this->writer().insert_region_data(region, this->env()); },
        "Track not registered for Sample Data: track_name: never-registered");
}

// ---- inserting a counter reading ---------------------------------------------------

// A reading of a counter that was not registered.
TYPED_TEST(run_time_errors, a_reading_of_an_unregistered_counter)
{
    this->start();
    auto unique_id = this->counter().unique_id;
    unique_id.name = "MISSING";
    typename TypeParam::writer::pmc_event_data_t reading;
    expect_error<std::runtime_error>(
        [&] { this->writer().insert_pmc_event_data(reading, unique_id); },
        "PMC Info not registered: pmc_id: [name=MISSING");
}

// ---- API v1 only -------------------------------------------------------------------

class run_time_errors_api_v1 : public run_time_errors<api1>
{};

// A kernel dispatch with a queue that was not registered.
TEST_F(run_time_errors_api_v1, a_kernel_dispatch_on_an_unregistered_queue)
{
    start();
    env().queue_id  = 1;
    env().stream_id = 1;
    api::v1::kernel_dispatch_data_t kernel;
    kernel.name = "kernel";
    expect_error<std::runtime_error>(
        [&] { writer().insert_kernel_dispatch_data(kernel, env()); },
        "Queue not registered: queue_id: 1");
}

// A memory copy without a name.
TEST_F(run_time_errors_api_v1, a_memory_copy_without_a_name)
{
    start();
    expect_error<std::runtime_error>(
        [&] { writer().insert_memory_copy_data(api::v1::memory_copy_data_t{}, env()); },
        "Primary key not found for key");
}

// A memory allocation of a type that is not ALLOC, FREE, REALLOC or RECLAIM.
TEST_F(run_time_errors_api_v1, a_memory_allocation_of_an_unknown_type)
{
    start();
    api::v1::memory_alloc_data_t alloc;
    alloc.type = "MALLOC";
    expect_error<std::runtime_error>(
        [&] { writer().insert_memory_alloc_data(alloc, env()); },
        "Invalid type value for Memory Alloc Data: type: MALLOC");
}

// A HIP event without a name.
TEST_F(run_time_errors_api_v1, a_hip_event_without_a_name)
{
    start();
    expect_error<std::runtime_error>(
        [&] { writer().insert_hip_event_data(api::v1::hip_event_data_t{}, env()); },
        "HIP event data requires a non-empty name");
}

// ---- API v2 only -------------------------------------------------------------------

class run_time_errors_api_v2 : public run_time_errors<api2>
{};

// The parent of an event is an event that was inserted before it. Events are numbered
// from 0 in the order they are inserted.
TEST_F(run_time_errors_api_v2, a_parent_event_that_was_not_inserted)
{
    start();
    auto region                            = named_region();
    region.event.emplace().parent_event_id = 4;
    expect_error<std::runtime_error>(
        [&] { writer().insert_region_data(region, env()); },
        "Event parent_event_id 4 is not an inserted event. The parent must be inserted "
        "first, 0 events so far.");
}

// An event cannot be its own parent. The first event is event 0.
TEST_F(run_time_errors_api_v2, an_event_as_its_own_parent)
{
    start();
    auto region                            = named_region();
    region.event.emplace().parent_event_id = 0;
    expect_error<std::runtime_error>([&] { writer().insert_region_data(region, env()); },
                                     "Event parent_event_id 0 is not an inserted event");
}

// A reading of a counter with a location needs an event. The reading is linked to the
// sample of the event.
TEST_F(run_time_errors_api_v2, a_streaming_reading_without_an_event)
{
    start();
    auto pmc               = counter();
    pmc.unique_id.location = api::v2::pmc_location_t{};
    writer().register_pmc_info(pmc);
    expect_error<std::runtime_error>(
        [&] {
            writer().insert_pmc_event_data(api::v2::pmc_event_data_t{}, pmc.unique_id);
        },
        "SPM PMC event data requires event data");
}

// The counter was registered at another location. The location is part of the counter.
TEST_F(run_time_errors_api_v2, a_reading_of_a_counter_at_another_location)
{
    start();
    auto pmc               = counter();
    pmc.unique_id.location = api::v2::pmc_location_t{};
    writer().register_pmc_info(pmc);

    auto other               = pmc.unique_id;
    other.location->instance = 5;
    expect_error<std::runtime_error>(
        [&] { writer().insert_pmc_event_data(api::v2::pmc_event_data_t{}, other); },
        "PMC Info not registered: pmc_id: [name=C");
}

// A kernel dispatch with a queue that was not registered. API v2 checks it as API v1.
TEST_F(run_time_errors_api_v2, a_kernel_dispatch_on_an_unregistered_queue)
{
    start();
    env().queue_id  = 1;
    env().stream_id = 1;
    api::v2::kernel_dispatch_data_t kernel;
    kernel.name = "kernel";
    expect_error<std::runtime_error>(
        [&] { writer().insert_kernel_dispatch_data(kernel, env()); },
        "Queue not registered: queue_id: 1");
}

// A blob of a layout that was not registered.
TEST_F(run_time_errors_api_v2, a_blob_of_a_layout_that_is_not_registered)
{
    start();
    api::v2::blob_event_data_t blob;
    blob.schema_id = 99;
    expect_error<std::runtime_error>(
        [&] { writer().insert_blob_event_data(blob, env()); },
        "Blob schema not registered: schema_id: 99");
}

// A field of a layout that was not registered.
TEST_F(run_time_errors_api_v2, a_blob_field_of_a_layout_that_is_not_registered)
{
    start();
    api::v2::blob_field_info_t field;
    field.schema_id = 99;
    field.name      = "value";
    field.data_type = "double";
    expect_error<std::runtime_error>([&] { writer().register_blob_field_info(field); },
                                     "Blob schema not registered: schema_id: 99");
}

// A blob layout with a byte order that is not little or big.
TEST_F(run_time_errors_api_v2, a_blob_layout_with_an_unknown_byte_order)
{
    start();
    api::v2::blob_schema_info_t layout;
    layout.node_id      = env().node_id.value();
    layout.process_id   = env().process_id.value();
    layout.name         = "layout";
    layout.source_table = "rocpd_pmc_event";
    layout.byte_order   = "middle";
    expect_error<std::invalid_argument>(
        [&] { writer().register_blob_schema_info(layout); },
        "Invalid blob schema byte_order: middle. Allowed: little or big.");
}

}  // namespace
