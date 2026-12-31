// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/callstack/chunk_framer.hpp"
#include "services/callstack/reader.hpp"
#include "services/callstack/records.hpp"
#include "services/callstack/self_exe.hpp"
#include "services/callstack/snapshot_codec.hpp"
#include "services/callstack/snapshot_ring.hpp"
#include "services/callstack/streaming_pipeline.hpp"
#include "services/callstack/tests/loaded_module.hpp"
#include "services/callstack/tests/mock_record_handler.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include <sys/types.h>

namespace rocprofsys::services::callstack
{
namespace
{
using ::testing::_;
using ::testing::AtLeast;
using ::testing::InSequence;
using ::testing::StrictMock;

constexpr pid_t         k_tid        = 42;
constexpr std::uint32_t k_stack_size = 64;
// Aligned to 8, so a snapshot has no edge bytes.
constexpr std::uint64_t k_stack_addr = 0x7000'0000;

/// A snapshot that owns its stack copy.
struct test_snapshot
{
    std::array<std::uint8_t, k_stack_size> stack{};
    snapshot                               value{ .timestamp_ns    = 1,
                                                  .stack_base_addr = k_stack_addr,
                                                  .stack_size      = k_stack_size };

    test_snapshot() { value.stack = stack.data(); }
    test_snapshot(const test_snapshot&)            = delete;
    test_snapshot& operator=(const test_snapshot&) = delete;
    test_snapshot(test_snapshot&&)                 = delete;
    test_snapshot& operator=(test_snapshot&&)      = delete;
    ~test_snapshot()                               = default;
};

/// A pipeline whose sink keeps one unit per call. On the heap: it holds a 1 MiB chunk.
class streaming_pipeline_test_interface : public ::testing::Test
{
protected:
    void read_all()
    {
        reader decoder;
        for(const auto& unit : m_units)
        {
            decoder.feed(unit, m_handler);
        }
    }

    std::vector<std::vector<std::byte>> m_units;
    std::atomic<std::size_t>            m_total{ 0 };
    std::atomic<std::size_t>            m_lost{ 0 };
    std::unique_ptr<streaming_pipeline> m_pipeline = std::make_unique<streaming_pipeline>(
        streaming_pipeline::config{ .sink =
                                        [this](std::span<const std::byte> unit) {
                                            m_units.emplace_back(unit.begin(),
                                                                 unit.end());
                                        },
                                    .total_counter = &m_total,
                                    .lost_counter  = &m_lost });
    test_snapshot                   m_sample;
    snapshot_window                 m_window;
    StrictMock<mock_record_handler> m_handler;
};
}  // namespace

TEST_F(streaming_pipeline_test_interface, module_list_is_the_first_record)
{
    m_pipeline->on_snapshot(k_tid, m_window, m_sample.value);
    m_pipeline->finalize();

    std::vector<module_info> modules;
    const InSequence         in_order;
    EXPECT_CALL(m_handler, on_maps_init(_))
        .Times(AtLeast(1))
        .WillRepeatedly([&modules](const maps_init_record& record) {
            modules.insert(modules.end(), record.modules.begin(), record.modules.end());
        });
    EXPECT_CALL(m_handler, on_snapshot(_));
    read_all();

    EXPECT_NE(std::ranges::find(modules, self_exe_path(), &module_info::path),
              modules.end());
    EXPECT_EQ(m_pipeline->internal_errors(), 0U);
}

TEST_F(streaming_pipeline_test_interface, records_are_counted_by_type_with_their_bytes)
{
    constexpr std::size_t k_lost_first  = 3;
    constexpr std::size_t k_lost_second = 4;
    // u64 timestamp, u64 cpu_time, u32 tid, u32 stack_size, u32 reg_mask.
    constexpr std::size_t k_delta_prefix_bytes = 28;
    // u16 word index, u16 word count, one word.
    constexpr std::size_t k_one_word_run_bytes = 12;
    constexpr std::size_t k_full_bytes =
        k_record_header_bytes + snapshot_encoder::k_full_prefix_bytes + k_stack_size;
    constexpr std::size_t k_register_delta_bytes =
        k_record_header_bytes + k_delta_prefix_bytes + sizeof(std::uint64_t);
    constexpr std::size_t k_stack_delta_bytes =
        k_record_header_bytes + k_delta_prefix_bytes + k_one_word_run_bytes;
    constexpr std::size_t k_repeat_bytes =
        k_record_header_bytes + snapshot_encoder::k_repeat_body_bytes;

    const auto write = [this] {
        m_pipeline->on_snapshot(k_tid, m_window, m_sample.value);
    };
    write();  // full
    write();  // repeat
    write();  // repeat
    write();  // repeat
    m_sample.value.regs[0] = 1;
    write();  // delta of a register
    m_sample.stack[0] = 1;
    write();  // delta of a stack word
    m_pipeline->on_lost(k_lost_first);
    m_pipeline->on_lost(k_lost_second);

    const auto       stats = m_pipeline->current_stats();
    const std::array counts{ stats.full_snapshots, stats.delta_snapshots,
                             stats.repeat_snapshots };
    EXPECT_EQ(counts, (std::array<std::uint64_t, 3>{ 1, 2, 3 }));
    EXPECT_EQ(stats.snapshot_bytes, k_full_bytes + k_register_delta_bytes +
                                        k_stack_delta_bytes + (3 * k_repeat_bytes));
    EXPECT_EQ(stats.internal_errors, 0U);
    EXPECT_EQ(m_total.load(), 6U);
    EXPECT_EQ(m_lost.load(), k_lost_first + k_lost_second);
}

TEST_F(streaming_pipeline_test_interface, finalize_writes_the_rest_once)
{
    ASSERT_FALSE(is_test_module_loaded());
    m_pipeline->on_snapshot(k_tid, m_window, m_sample.value);
    ASSERT_TRUE(m_units.empty());

    // Loaded after the last poll: only finalize() can report it.
    loaded_module library;
    ASSERT_NE(library.function(), nullptr) << k_test_module_path;
    m_pipeline->finalize();
    const auto units = m_units.size();

    // A change and a sample that a second finalize() must not write.
    library.unload();
    m_pipeline->on_snapshot(k_tid, m_window, m_sample.value);
    m_pipeline->finalize();
    EXPECT_EQ(m_units.size(), units);

    maps_delta_record delta;
    const InSequence  in_order;
    EXPECT_CALL(m_handler, on_maps_init(_)).Times(AtLeast(1));
    EXPECT_CALL(m_handler, on_snapshot(_));
    EXPECT_CALL(m_handler, on_maps_delta(_))
        .WillOnce([&delta](const maps_delta_record& record) { delta = record; });
    read_all();

    EXPECT_EQ(delta.operation, maps_delta_record::op::add);
    EXPECT_EQ(delta.module.path, k_test_module_path);
}

TEST_F(streaming_pipeline_test_interface, abandon_writes_nothing_more)
{
    ASSERT_FALSE(is_test_module_loaded());
    m_pipeline->on_snapshot(k_tid, m_window, m_sample.value);
    ASSERT_TRUE(m_units.empty());
    m_pipeline->abandon();

    // A change and a sample that nothing may write.
    const loaded_module library;
    ASSERT_NE(library.function(), nullptr) << k_test_module_path;
    m_pipeline->on_snapshot(k_tid, m_window, m_sample.value);
    m_pipeline->finalize();
    EXPECT_EQ(m_pipeline->current_stats().full_snapshots, 1U);
    EXPECT_EQ(m_pipeline->current_stats().repeat_snapshots, 0U);

    m_pipeline.reset();
    EXPECT_TRUE(m_units.empty());
}
}  // namespace rocprofsys::services::callstack
