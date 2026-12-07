// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Writer contract: the register-before-insert and value rules rocpd_processor_t relies
// on. Every test runs against both fake_writer and the real profiler_hub::writer_t and
// expects the same outcome, so the fake cannot drift from the real writer without a
// failing test here. A rule the fake enforces needs a test here; otherwise nothing
// ties it to the real writer.

#include "core/trace_cache/profiler_hub_policy.hpp"

#include "fake_profiler_hub_writer.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <fmt/format.h>
#include <memory>
#include <optional>
#include <profiler-hub/cpp/storage.hpp>
#include <profiler-hub/cpp/writer.hpp>
#include <stdexcept>
#include <unistd.h>

namespace
{

namespace fs = std::filesystem;

using rocprofsys::trace_cache::profiler_hub_policy;
using rocprofsys::trace_cache::testing::mock_profiler_hub::fake_writer;
using rocprofsys::trace_cache::testing::mock_profiler_hub::policy;

constexpr size_t k_node        = 1;
constexpr size_t k_pid         = 2;
constexpr size_t k_thread      = 3;
constexpr size_t k_queue       = 4;
constexpr size_t k_stream      = 5;
constexpr size_t k_code_object = 6;
constexpr size_t k_kernel      = 7;
constexpr size_t k_node_hash   = 11;
constexpr size_t k_start_ns    = 10;
constexpr size_t k_end_ns      = 20;

constexpr const char* k_storage_uuid = "0123456789abcdef";

template <typename Writer>
struct writer_factory;

template <>
struct writer_factory<fake_writer>
{
    static std::unique_ptr<fake_writer> make(const fs::path&)
    {
        return std::make_unique<fake_writer>();
    }
};

template <>
struct writer_factory<::profiler_hub::writer_t>
{
    static std::unique_ptr<::profiler_hub::writer_t> make(const fs::path& directory)
    {
        return std::make_unique<::profiler_hub::writer_t>(
            std::make_unique<::profiler_hub::storage_t>(
                (directory / "contract.db").string(), k_storage_uuid));
    }
};

template <typename Policy>
class writer_contract_test : public ::testing::Test
{
protected:
    using types  = typename Policy::types;
    using writer = typename Policy::writer_t;

    void SetUp() override
    {
        static std::atomic<int> s_counter{ 0 };
        m_directory =
            fs::temp_directory_path() / fmt::format("rocprofsys_writer_contract_{}_{}",
                                                    ::getpid(), s_counter.fetch_add(1));
        fs::create_directories(m_directory);
        m_writer = writer_factory<writer>::make(m_directory);
    }

    void TearDown() override
    {
        m_writer.reset();
        fs::remove_all(m_directory);
    }

    writer& under_test() { return *m_writer; }

    // ---- rows ----------------------------------------------------------------

    static typename types::agent_unique_id_t agent_id(const char* type  = "GPU",
                                                      size_t      index = 0)
    {
        typename types::agent_unique_id_t uid;
        uid.agent_type = type;
        uid.type_index = index;
        return uid;
    }

    static typename types::trace_environment_t env()
    {
        typename types::trace_environment_t result;
        result.node_id    = k_node;
        result.process_id = k_pid;
        result.thread_id  = k_thread;
        return result;
    }

    static typename types::trace_environment_t env_with_agent_queue_stream()
    {
        auto result      = env();
        result.agent_id  = agent_id();
        result.queue_id  = k_queue;
        result.stream_id = k_stream;
        return result;
    }

    static typename types::track_info_t track(const char* name = "track")
    {
        typename types::track_info_t result;
        result.name       = name;
        result.node_id    = k_node;
        result.process_id = k_pid;
        result.thread_id  = k_thread;
        return result;
    }

    static typename types::event_data_t event()
    {
        typename types::event_data_t result;
        result.stack_id       = 1;
        result.event_category = "category";
        return result;
    }

    static typename types::pmc_info_t pmc(const char* arch = "GPU")
    {
        typename types::pmc_info_t result;
        result.unique_id.name     = "counter";
        result.unique_id.agent_id = agent_id();
        result.target_arch        = arch;
        result.symbol             = "counter";
        result.node_id            = k_node;
        result.process_id         = k_pid;
        return result;
    }

    static typename types::region_data_t region()
    {
        typename types::region_data_t result;
        result.name            = "region";
        result.start_timestamp = k_start_ns;
        result.end_timestamp   = k_end_ns;
        return result;
    }

    static typename types::arg_data_t arg(const char* type, const char* name)
    {
        typename types::arg_data_t result;
        result.type     = type;
        result.name     = name;
        result.position = 0;
        return result;
    }

    static typename types::memory_alloc_data_t memory_alloc(const char* type  = "ALLOC",
                                                            const char* level = "REAL")
    {
        typename types::memory_alloc_data_t result;
        result.type            = type;
        result.level           = level;
        result.start_timestamp = k_start_ns;
        result.end_timestamp   = k_end_ns;
        return result;
    }

    // ---- registration helpers (each seeds what the previous one needs) --------

    void seed_node()
    {
        typename types::node_info_t node;
        node.node_id    = k_node;
        node.hash       = k_node_hash;
        node.machine_id = "machine";
        under_test().register_node_info(node);
    }

    void seed_process()
    {
        seed_node();
        typename types::process_info_t process;
        process.pid     = k_pid;
        process.node_id = k_node;
        under_test().register_process_info(process);
    }

    void seed_thread()
    {
        seed_process();
        typename types::thread_info_t thread;
        thread.thread_id  = k_thread;
        thread.node_id    = k_node;
        thread.process_id = k_pid;
        under_test().register_thread_info(thread);
    }

    void seed_agent()
    {
        seed_process();
        typename types::agent_info_t agent;
        agent.unique_id  = agent_id();
        agent.node_id    = k_node;
        agent.process_id = k_pid;
        under_test().register_agent_info(agent);
    }

    void seed_queue()
    {
        seed_process();
        typename types::queue_info_t queue;
        queue.queue_id   = k_queue;
        queue.node_id    = k_node;
        queue.process_id = k_pid;
        under_test().register_queue_info(queue);
    }

    void seed_stream()
    {
        seed_process();
        typename types::stream_info_t stream;
        stream.stream_id  = k_stream;
        stream.node_id    = k_node;
        stream.process_id = k_pid;
        under_test().register_stream_info(stream);
    }

    void seed_code_object()
    {
        seed_agent();
        typename types::code_object_info_t code_object;
        code_object.id         = k_code_object;
        code_object.node_id    = k_node;
        code_object.process_id = k_pid;
        code_object.agent_id   = agent_id();
        under_test().register_code_object_info(code_object);
    }

    void seed_kernel_symbol()
    {
        seed_code_object();
        typename types::kernel_symbol_info_t kernel_symbol;
        kernel_symbol.id          = k_kernel;
        kernel_symbol.node_id     = k_node;
        kernel_symbol.process_id  = k_pid;
        kernel_symbol.code_obj_id = k_code_object;
        under_test().register_kernel_symbol_info(kernel_symbol);
    }

    void seed_track()
    {
        seed_thread();
        under_test().register_track_info(track());
    }

    void seed_pmc()
    {
        seed_agent();
        under_test().register_pmc_info(pmc());
    }

    [[nodiscard]] static types::kernel_dispatch_data_t kernel_dispatch()
    {
        typename types::kernel_dispatch_data_t result;
        result.kernel_symbol_id = k_kernel;
        result.code_object_id   = k_code_object;
        result.start_timestamp  = k_start_ns;
        result.end_timestamp    = k_end_ns;
        return result;
    }

private:
    fs::path                m_directory;
    std::unique_ptr<writer> m_writer;
};

using writers_under_test = ::testing::Types<policy, profiler_hub_policy>;
TYPED_TEST_SUITE(writer_contract_test, writers_under_test);

// ---- registration -------------------------------------------------------------

TYPED_TEST(writer_contract_test, process_requires_a_registered_node)
{
    typename TestFixture::types::process_info_t process;
    process.pid     = k_pid;
    process.node_id = k_node;

    EXPECT_THROW(this->under_test().register_process_info(process), std::runtime_error);
    this->seed_node();
    EXPECT_NO_THROW(this->under_test().register_process_info(process));
}

TYPED_TEST(writer_contract_test, registering_the_same_entity_twice_is_accepted)
{
    EXPECT_NO_THROW({
        this->seed_thread();
        this->seed_thread();
    });
    EXPECT_NO_THROW({
        this->seed_agent();
        this->seed_agent();
    });
    EXPECT_NO_THROW({
        this->seed_queue();
        this->seed_queue();
    });
}

TYPED_TEST(writer_contract_test, agent_requires_a_registered_process)
{
    typename TestFixture::types::agent_info_t agent;
    agent.unique_id  = TestFixture::agent_id();
    agent.node_id    = k_node;
    agent.process_id = k_pid;

    this->seed_node();
    EXPECT_THROW(this->under_test().register_agent_info(agent), std::runtime_error);
    this->seed_process();
    EXPECT_NO_THROW(this->under_test().register_agent_info(agent));
}

TYPED_TEST(writer_contract_test, agent_type_must_be_cpu_gpu_or_nic)
{
    this->seed_process();
    typename TestFixture::types::agent_info_t agent;
    agent.node_id    = k_node;
    agent.process_id = k_pid;

    agent.unique_id = TestFixture::agent_id("TPU", 0);
    EXPECT_THROW(this->under_test().register_agent_info(agent), std::invalid_argument);

    for(const char* type : { "CPU", "GPU", "NIC" })
    {
        agent.unique_id = TestFixture::agent_id(type, 0);
        EXPECT_NO_THROW(this->under_test().register_agent_info(agent)) << type;
    }
}

TYPED_TEST(writer_contract_test, pmc_info_requires_a_registered_agent)
{
    this->seed_process();
    EXPECT_THROW(this->under_test().register_pmc_info(TestFixture::pmc()),
                 std::runtime_error);
    this->seed_agent();
    EXPECT_NO_THROW(this->under_test().register_pmc_info(TestFixture::pmc()));
}

TYPED_TEST(writer_contract_test, pmc_target_arch_must_be_cpu_gpu_or_nic)
{
    this->seed_agent();
    EXPECT_THROW(this->under_test().register_pmc_info(TestFixture::pmc("gfx90a")),
                 std::invalid_argument);
    EXPECT_NO_THROW(this->under_test().register_pmc_info(TestFixture::pmc("GPU")));
}

TYPED_TEST(writer_contract_test, thread_requires_a_registered_process)
{
    typename TestFixture::types::thread_info_t thread;
    thread.thread_id  = k_thread;
    thread.node_id    = k_node;
    thread.process_id = k_pid;

    this->seed_node();
    EXPECT_THROW(this->under_test().register_thread_info(thread), std::runtime_error);
    this->seed_process();
    EXPECT_NO_THROW(this->under_test().register_thread_info(thread));
}

TYPED_TEST(writer_contract_test, stream_and_queue_require_a_registered_process)
{
    typename TestFixture::types::stream_info_t stream;
    stream.stream_id  = k_stream;
    stream.node_id    = k_node;
    stream.process_id = k_pid;
    typename TestFixture::types::queue_info_t queue;
    queue.queue_id   = k_queue;
    queue.node_id    = k_node;
    queue.process_id = k_pid;

    this->seed_node();
    EXPECT_THROW(this->under_test().register_stream_info(stream), std::runtime_error);
    EXPECT_THROW(this->under_test().register_queue_info(queue), std::runtime_error);
    this->seed_process();
    EXPECT_NO_THROW(this->under_test().register_stream_info(stream));
    EXPECT_NO_THROW(this->under_test().register_queue_info(queue));
}

TYPED_TEST(writer_contract_test, code_object_requires_its_agent_to_be_registered)
{
    typename TestFixture::types::code_object_info_t code_object;
    code_object.id         = k_code_object;
    code_object.node_id    = k_node;
    code_object.process_id = k_pid;
    code_object.agent_id   = TestFixture::agent_id();

    this->seed_process();
    EXPECT_THROW(this->under_test().register_code_object_info(code_object),
                 std::runtime_error);
    this->seed_agent();
    EXPECT_NO_THROW(this->under_test().register_code_object_info(code_object));
}

TYPED_TEST(writer_contract_test, kernel_symbol_requires_a_registered_code_object)
{
    typename TestFixture::types::kernel_symbol_info_t kernel_symbol;
    kernel_symbol.id          = k_kernel;
    kernel_symbol.node_id     = k_node;
    kernel_symbol.process_id  = k_pid;
    kernel_symbol.code_obj_id = k_code_object;

    this->seed_agent();
    EXPECT_THROW(this->under_test().register_kernel_symbol_info(kernel_symbol),
                 std::runtime_error);
    this->seed_code_object();
    EXPECT_NO_THROW(this->under_test().register_kernel_symbol_info(kernel_symbol));
}

TYPED_TEST(writer_contract_test, track_requires_a_registered_node)
{
    EXPECT_THROW(this->under_test().register_track_info(TestFixture::track()),
                 std::runtime_error);
    this->seed_thread();
    EXPECT_NO_THROW(this->under_test().register_track_info(TestFixture::track()));
}

TYPED_TEST(writer_contract_test, track_validates_its_optional_process_and_thread)
{
    this->seed_process();
    EXPECT_THROW(this->under_test().register_track_info(TestFixture::track()),
                 std::runtime_error);

    auto without_thread      = TestFixture::track("process track");
    without_thread.thread_id = std::nullopt;
    EXPECT_NO_THROW(this->under_test().register_track_info(without_thread));

    auto unknown_process       = TestFixture::track("unknown process");
    unknown_process.process_id = k_pid + 1;
    unknown_process.thread_id  = std::nullopt;
    EXPECT_THROW(this->under_test().register_track_info(unknown_process),
                 std::runtime_error);
}

TYPED_TEST(writer_contract_test, empty_string_cannot_be_registered)
{
    EXPECT_THROW(this->under_test().register_string(""), std::runtime_error);
    EXPECT_NO_THROW(this->under_test().register_string("name"));
}

// ---- region ---------------------------------------------------------------------

TYPED_TEST(writer_contract_test, region_requires_a_registered_thread)
{
    this->seed_process();
    EXPECT_THROW(
        this->under_test().insert_region_data(TestFixture::region(), TestFixture::env()),
        std::runtime_error);
    this->seed_thread();
    EXPECT_NO_THROW(
        this->under_test().insert_region_data(TestFixture::region(), TestFixture::env()));
}

TYPED_TEST(writer_contract_test, region_args_require_event_data)
{
    this->seed_thread();
    auto region = TestFixture::region();
    region.args.push_back(TestFixture::arg("int", "count"));

    EXPECT_THROW(this->under_test().insert_region_data(region, TestFixture::env()),
                 std::runtime_error);
    region.event = TestFixture::event();
    EXPECT_NO_THROW(this->under_test().insert_region_data(region, TestFixture::env()));
}

TYPED_TEST(writer_contract_test, region_args_need_a_type_and_a_name)
{
    this->seed_thread();
    auto region  = TestFixture::region();
    region.event = TestFixture::event();

    region.args = { TestFixture::arg("", "count") };
    EXPECT_THROW(this->under_test().insert_region_data(region, TestFixture::env()),
                 std::runtime_error);
    region.args = { TestFixture::arg("int", "") };
    EXPECT_THROW(this->under_test().insert_region_data(region, TestFixture::env()),
                 std::runtime_error);
    region.args = { TestFixture::arg("int", "count") };
    EXPECT_NO_THROW(this->under_test().insert_region_data(region, TestFixture::env()));
}

TYPED_TEST(writer_contract_test, region_event_requires_its_environment_track)
{
    this->seed_thread();
    auto env       = TestFixture::env();
    env.track_name = "track";
    auto region    = TestFixture::region();

    // Without an event the writer does not look the track up.
    EXPECT_NO_THROW(this->under_test().insert_region_data(region, env));

    region.event = TestFixture::event();
    EXPECT_THROW(this->under_test().insert_region_data(region, env), std::runtime_error);
    this->seed_track();
    EXPECT_NO_THROW(this->under_test().insert_region_data(region, env));
}

// ---- pmc event -------------------------------------------------------------------

TYPED_TEST(writer_contract_test, pmc_event_requires_a_registered_pmc)
{
    this->seed_agent();
    typename TestFixture::types::pmc_event_data_t pmc_event;
    pmc_event.sample.track = TestFixture::track();

    EXPECT_THROW(
        this->under_test().insert_pmc_event_data(pmc_event, TestFixture::pmc().unique_id),
        std::runtime_error);
    this->seed_pmc();
    EXPECT_NO_THROW(this->under_test().insert_pmc_event_data(
        pmc_event, TestFixture::pmc().unique_id));
}

TYPED_TEST(writer_contract_test, pmc_event_with_event_data_requires_its_sample_track)
{
    this->seed_pmc();
    this->seed_thread();
    typename TestFixture::types::pmc_event_data_t pmc_event;
    pmc_event.sample.track = TestFixture::track();
    pmc_event.event        = TestFixture::event();

    EXPECT_THROW(
        this->under_test().insert_pmc_event_data(pmc_event, TestFixture::pmc().unique_id),
        std::runtime_error);
    this->seed_track();
    EXPECT_NO_THROW(this->under_test().insert_pmc_event_data(
        pmc_event, TestFixture::pmc().unique_id));
}

// ---- kernel dispatch -------------------------------------------------------------

TYPED_TEST(writer_contract_test, kernel_dispatch_requires_every_referenced_entity)
{
    const auto dispatch = this->kernel_dispatch();
    const auto env      = TestFixture::env_with_agent_queue_stream();

    this->seed_thread();
    EXPECT_THROW(this->under_test().insert_kernel_dispatch_data(dispatch, env),
                 std::runtime_error);  // agent
    this->seed_agent();
    EXPECT_THROW(this->under_test().insert_kernel_dispatch_data(dispatch, env),
                 std::runtime_error);  // queue
    this->seed_queue();
    EXPECT_THROW(this->under_test().insert_kernel_dispatch_data(dispatch, env),
                 std::runtime_error);  // stream
    this->seed_stream();
    EXPECT_THROW(this->under_test().insert_kernel_dispatch_data(dispatch, env),
                 std::runtime_error);  // kernel symbol
    this->seed_kernel_symbol();
    EXPECT_NO_THROW(this->under_test().insert_kernel_dispatch_data(dispatch, env));
}

// ---- memory copy -----------------------------------------------------------------

TYPED_TEST(writer_contract_test, memory_copy_validates_the_entities_it_names)
{
    this->seed_thread();
    typename TestFixture::types::memory_copy_data_t copy;
    copy.name            = "copy";
    copy.start_timestamp = k_start_ns;
    copy.end_timestamp   = k_end_ns;

    // Agents, queue and stream are optional on a copy.
    EXPECT_NO_THROW(this->under_test().insert_memory_copy_data(copy, TestFixture::env()));

    copy.src_agent_id = TestFixture::agent_id();
    EXPECT_THROW(this->under_test().insert_memory_copy_data(copy, TestFixture::env()),
                 std::runtime_error);
    copy.src_agent_id = std::nullopt;
    copy.dst_agent_id = TestFixture::agent_id();
    EXPECT_THROW(this->under_test().insert_memory_copy_data(copy, TestFixture::env()),
                 std::runtime_error);
    this->seed_agent();
    EXPECT_NO_THROW(this->under_test().insert_memory_copy_data(copy, TestFixture::env()));

    auto env     = TestFixture::env();
    env.queue_id = k_queue;
    EXPECT_THROW(this->under_test().insert_memory_copy_data(copy, env),
                 std::runtime_error);
    this->seed_queue();
    EXPECT_NO_THROW(this->under_test().insert_memory_copy_data(copy, env));

    env.stream_id = k_stream;
    EXPECT_THROW(this->under_test().insert_memory_copy_data(copy, env),
                 std::runtime_error);
    this->seed_stream();
    EXPECT_NO_THROW(this->under_test().insert_memory_copy_data(copy, env));
}

TYPED_TEST(writer_contract_test, memory_copy_event_requires_its_environment_track)
{
    this->seed_thread();
    typename TestFixture::types::memory_copy_data_t copy;
    copy.name      = "copy";
    copy.event     = TestFixture::event();
    auto env       = TestFixture::env();
    env.track_name = "track";

    EXPECT_THROW(this->under_test().insert_memory_copy_data(copy, env),
                 std::runtime_error);
    this->seed_track();
    EXPECT_NO_THROW(this->under_test().insert_memory_copy_data(copy, env));
}

// ---- memory alloc ----------------------------------------------------------------

TYPED_TEST(writer_contract_test, memory_alloc_type_must_be_a_known_operation)
{
    this->seed_thread();
    EXPECT_THROW(this->under_test().insert_memory_alloc_data(
                     TestFixture::memory_alloc("MALLOC"), TestFixture::env()),
                 std::runtime_error);
    for(const char* type : { "ALLOC", "FREE", "REALLOC", "RECLAIM" })
    {
        EXPECT_NO_THROW(this->under_test().insert_memory_alloc_data(
            TestFixture::memory_alloc(type), TestFixture::env()))
            << type;
    }
}

TYPED_TEST(writer_contract_test, memory_alloc_level_must_be_a_known_level)
{
    this->seed_thread();
    EXPECT_THROW(this->under_test().insert_memory_alloc_data(
                     TestFixture::memory_alloc("ALLOC", "PHYSICAL"), TestFixture::env()),
                 std::runtime_error);
    for(const char* level : { "REAL", "VIRTUAL", "SCRATCH" })
    {
        EXPECT_NO_THROW(this->under_test().insert_memory_alloc_data(
            TestFixture::memory_alloc("ALLOC", level), TestFixture::env()))
            << level;
    }
}

TYPED_TEST(writer_contract_test, memory_alloc_validates_the_entities_it_names)
{
    this->seed_thread();
    auto env     = TestFixture::env();
    env.agent_id = TestFixture::agent_id();
    EXPECT_THROW(
        this->under_test().insert_memory_alloc_data(TestFixture::memory_alloc(), env),
        std::runtime_error);
    this->seed_agent();
    EXPECT_NO_THROW(
        this->under_test().insert_memory_alloc_data(TestFixture::memory_alloc(), env));

    env.queue_id = k_queue;
    EXPECT_THROW(
        this->under_test().insert_memory_alloc_data(TestFixture::memory_alloc(), env),
        std::runtime_error);
    this->seed_queue();
    EXPECT_NO_THROW(
        this->under_test().insert_memory_alloc_data(TestFixture::memory_alloc(), env));

    env.stream_id = k_stream;
    EXPECT_THROW(
        this->under_test().insert_memory_alloc_data(TestFixture::memory_alloc(), env),
        std::runtime_error);
    this->seed_stream();
    EXPECT_NO_THROW(
        this->under_test().insert_memory_alloc_data(TestFixture::memory_alloc(), env));
}

// ---- flush -----------------------------------------------------------------------

TYPED_TEST(writer_contract_test, flush_accepts_a_fully_registered_run)
{
    this->seed_kernel_symbol();
    this->seed_track();
    this->seed_queue();
    this->seed_stream();
    EXPECT_NO_THROW(this->under_test().insert_kernel_dispatch_data(
        this->kernel_dispatch(), TestFixture::env_with_agent_queue_stream()));
    EXPECT_NO_THROW(this->under_test().flush_in_memory_data_to_disk());
}

}  // namespace
