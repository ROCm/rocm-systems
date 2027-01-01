// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common/path.hpp"
#include "core/trace_cache/sampling_cpu_clock_processor.hpp"
#include "services/callstack/tests/elf_file.hpp"

#include "stream_writer.hpp"

#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <sys/types.h>
#include <unistd.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace rocprofsys::trace_cache
{
namespace
{
using services::callstack::symbols::elf_file;
using ::testing::ElementsAre;

constexpr pid_t         k_pid     = 1;
constexpr std::uint32_t k_tid     = 7;
constexpr std::uint32_t k_other   = 8;
constexpr std::uint64_t k_address = 0x1234'abcd;
constexpr std::uint64_t k_base    = 0x7f00'0040'0000;
constexpr std::uint64_t k_offset  = 0x100;
constexpr std::uint64_t k_cpu     = 1000;
// Two sample times
constexpr std::uint64_t k_first  = 10'000;
constexpr std::uint64_t k_second = 20'000;

/// Label, number of samples and CPU time of a row.
struct row
{
    std::string   label;
    std::uint64_t count;
    std::uint64_t cpu_ns;

    bool operator==(const row&) const = default;
};

class sampling_cpu_clock_processor_test_interface : public ::testing::Test
{
protected:
    void SetUp() override
    {
        m_directory = std::filesystem::temp_directory_path() /
                      ("sampling_cpu_clock_processor_" + std::to_string(::getpid()));
        std::filesystem::remove_all(m_directory);
    }

    void TearDown() override { std::filesystem::remove_all(m_directory); }

    void snapshot(std::uint32_t tid, std::uint64_t timestamp_ns, std::uint64_t cpu_ns)
    {
        m_stream.snapshot(tid, timestamp_ns, k_address, cpu_ns);
    }

    /// Processes the stream and returns the rows of the JSON file, if there is one.
    std::vector<row> process(std::vector<std::string> skipped = {})
    {
        auto const json_path = m_directory / "sampling_cpu_clock.json";
        sampling_cpu_clock_processor_t processor{ k_pid,
                                                  { .json_path = json_path.string() },
                                                  std::move(skipped) };
        for(const auto& chunk : m_stream.take_chunks())
        {
            processor.handle(chunk);
        }
        processor.finalize_processing();

        std::vector<row> rows;
        std::ifstream    file{ json_path };
        if(!file)
        {
            return rows;
        }
        auto const document = nlohmann::json::parse(file);
        for(const auto& entry : document.at("rocprofiler-systems")
                                    .at("sampling_cpu_clock")
                                    .at("ranks")
                                    .at(0)
                                    .at("graph"))
        {
            rows.push_back(
                { .label  = entry.at("prefix").get<std::string>(),
                  .count  = entry.at("entry").at("laps").get<std::uint64_t>(),
                  .cpu_ns = entry.at("entry").at("value").get<std::uint64_t>() });
        }
        return rows;
    }

    testing::stream_writer m_stream;
    std::filesystem::path  m_directory;
};

TEST_F(sampling_cpu_clock_processor_test_interface,
       samples_of_one_thread_are_separate_stacks)
{
    snapshot(k_tid, k_first, k_cpu);
    snapshot(k_tid, k_second, 2 * k_cpu);

    EXPECT_THAT(process(), ElementsAre(row{ "|0>>> 0x1234abcd", 2, 3 * k_cpu }));
}

TEST_F(sampling_cpu_clock_processor_test_interface, threads_in_turn_keep_their_own_time)
{
    snapshot(k_tid, k_first, k_cpu);
    snapshot(k_other, k_first, 2 * k_cpu);
    snapshot(k_tid, k_second, k_cpu);
    snapshot(k_other, k_second, 2 * k_cpu);

    EXPECT_THAT(process(), ElementsAre(row{ "|0>>> 0x1234abcd", 2, 2 * k_cpu },
                                       row{ "|1>>> 0x1234abcd", 2, 4 * k_cpu }));
}

TEST_F(sampling_cpu_clock_processor_test_interface, the_last_stack_is_not_lost)
{
    snapshot(k_tid, k_first, k_cpu);

    EXPECT_THAT(process(), ElementsAre(row{ "|0>>> 0x1234abcd", 1, k_cpu }));
}

TEST_F(sampling_cpu_clock_processor_test_interface,
       frames_of_skipped_modules_are_left_out)
{
    const elf_file library{ { { .name = "inside", .address = 0x3100, .size = 0x10 } } };
    m_stream.modules({ .timestamp_ns = 1,
                       .modules      = { { .base_va     = k_base,
                                           .size        = elf_file::k_code_size,
                                           .file_offset = elf_file::k_code_offset,
                                           .path        = library.path() } } });
    m_stream.snapshot(k_tid, k_first, k_base + k_offset, k_cpu);
    snapshot(k_tid, k_second, k_cpu);

    EXPECT_THAT(process({ path::filename(library.path()) }),
                ElementsAre(row{ "|0>>> 0x1234abcd", 1, k_cpu }));
}

TEST_F(sampling_cpu_clock_processor_test_interface, no_sample_writes_no_file)
{
    EXPECT_TRUE(process().empty());
    EXPECT_FALSE(std::filesystem::exists(m_directory));
}

}  // namespace
}  // namespace rocprofsys::trace_cache
