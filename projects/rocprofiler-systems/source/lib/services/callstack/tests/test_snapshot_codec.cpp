// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/callstack/chunk_framer.hpp"
#include "services/callstack/reader.hpp"
#include "services/callstack/records.hpp"
#include "services/callstack/snapshot_codec.hpp"
#include "services/callstack/snapshot_regs.hpp"
#include "services/callstack/snapshot_ring.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rocprofsys::services::callstack
{
namespace
{
constexpr std::uint32_t k_tid   = 42;
constexpr std::uint64_t k_word  = sizeof(std::uint64_t);
constexpr std::uint64_t k_stack = 0x7ffd'1234'5000;
// Where the fields of a delta body start.
constexpr std::size_t k_tid_at        = 16;
constexpr std::size_t k_stack_size_at = 20;
constexpr std::size_t k_reg_mask_at   = 24;
constexpr std::size_t k_regs_at       = 28;

using bytes_t = std::vector<std::byte>;

struct rebuilt_snapshot
{
    std::uint64_t                                   timestamp_ns = 0;
    std::uint64_t                                   cpu_time_ns  = 0;
    std::uint32_t                                   tid          = 0;
    std::array<std::uint64_t, k_snapshot_reg_count> regs{};
    std::uint64_t                                   stack_addr = 0;
    bytes_t                                         stack;
};

struct recording_handler : record_handler_interface
{
    void on_maps_init(const maps_init_record&) override {}
    void on_maps_delta(const maps_delta_record&) override {}
    void on_snapshot(const snapshot_record& record) override
    {
        snapshots.push_back({ .timestamp_ns = record.timestamp_ns,
                              .cpu_time_ns  = record.cpu_time_ns,
                              .tid          = record.tid,
                              .regs         = record.regs,
                              .stack_addr   = record.stack_addr,
                              .stack = { record.stack.begin(), record.stack.end() } });
    }

    std::vector<rebuilt_snapshot> snapshots;
};

/// A snapshot outside a ring, with its own memory for the stack copy.
struct owned_snapshot : snapshot
{
    std::vector<std::uint8_t> memory;
};

/// A thread's stack memory; make_snapshot() copies from it as the signal handler does,
/// from `offset` on: that is below RSP.
struct simulated_stack
{
    static constexpr std::size_t k_bytes = 4 * std::size_t{ k_snapshot_stack_bytes };
    // Gives each snapshot another CPU time, above 32 bits.
    static constexpr std::uint64_t k_cpu_time_factor = 10'000'000'000;

    simulated_stack()
    : memory(k_bytes)
    {
        for(auto& byte : memory)
        {
            byte = static_cast<std::byte>(random());
        }
        for(auto& reg : regs)
        {
            reg = random();
        }
        move_to(k_bytes - k_snapshot_stack_bytes);
    }

    void move_to(std::size_t new_offset)
    {
        offset           = new_offset;
        regs[k_slot_rsp] = k_stack + offset + k_snapshot_bytes_below_rsp;
    }

    void change_words(std::size_t count)
    {
        for(std::size_t i = 0; i < count; ++i)
        {
            const auto value = random();
            const auto position =
                offset + (random() % (memory.size() - offset - k_word + 1));
            std::memcpy(memory.data() + position, &value, k_word);
        }
    }

    [[nodiscard]] owned_snapshot make_snapshot(std::uint64_t timestamp_ns) const
    {
        owned_snapshot made;
        made.timestamp_ns    = timestamp_ns;
        made.cpu_time_ns     = k_cpu_time_factor * timestamp_ns;
        made.stack_base_addr = k_stack + offset;
        // Shorter at the top of the stack, as process_vm_readv() returns it.
        made.stack_size = static_cast<std::uint32_t>(
            std::min<std::size_t>(k_snapshot_stack_bytes, memory.size() - offset));
        made.regs = regs;
        made.memory.resize(made.stack_size);
        made.stack = made.memory.data();
        std::memcpy(made.stack, memory.data() + offset, made.stack_size);
        return made;
    }

    static constexpr std::uint64_t k_seed = 7;

    std::mt19937_64                                 random{ k_seed };
    bytes_t                                         memory;
    std::size_t                                     offset = 0;
    std::array<std::uint64_t, k_snapshot_reg_count> regs{};
};

/// Changes the stack and the registers as a running thread does between two samples.
void
random_step(simulated_stack& stack)
{
    constexpr std::size_t k_many_words = 20'000;
    // What happens to the stack before a snapshot: one of 10 equally likely actions.
    // Those below k_go_deeper change a few words.
    constexpr std::uint64_t k_go_deeper       = 4;
    constexpr std::uint64_t k_go_shallower    = 5;
    constexpr std::uint64_t k_change_register = 6;
    constexpr std::uint64_t k_jump            = 7;
    constexpr std::uint64_t k_change_many     = 8;
    constexpr std::uint64_t k_few_words       = 40;
    constexpr std::uint64_t k_jump_odds       = 5;
    constexpr std::uint64_t k_many_odds       = 50;
    constexpr std::uint64_t k_regs_below_rsp  = 7;
    constexpr std::size_t   k_top_margin      = 16;

    const auto action = stack.random() % 10;
    if(action < k_go_deeper)
    {
        stack.change_words(stack.random() % k_few_words);
    }
    if(action == k_go_deeper || action == k_go_shallower)
    {
        // Up to 4 KiB deeper or shallower; near the top the copy is short.
        const auto limit = simulated_stack::k_bytes - k_top_margin;
        const auto step  = stack.random() % 4096;
        const auto moved = action == k_go_deeper
                               ? stack.offset - std::min(stack.offset, step)
                               : std::min(limit, stack.offset + step);
        stack.move_to(moved & ~(k_word - 1));
    }
    if(action == k_change_register)
    {
        stack.regs[stack.random() % k_regs_below_rsp] = stack.random();
    }
    if(action == k_jump && stack.random() % k_jump_odds == 0)
    {
        // An unaligned stack pointer, and a jump to another part of the stack.
        stack.move_to(stack.random() % (simulated_stack::k_bytes - k_top_margin));
    }
    if(action == k_change_many && stack.random() % k_many_odds == 0)
    {
        stack.change_words(k_many_words);
    }
}

/// Writes snapshots through the framer and reads the stream back.
class snapshot_codec_test_interface : public ::testing::Test
{
protected:
    snapshot_encoder::result write(const snapshot& now)
    {
        const auto encoded = m_encoder.encode(m_window, k_tid, now);
        m_types.push_back(encoded.type);
        m_framer.write_encoded(encoded.type, encoded.body);
        return encoded;
    }

    /// The snapshots written since the last call.
    [[nodiscard]] std::vector<rebuilt_snapshot> read_back()
    {
        m_framer.flush();
        recording_handler handler;
        for(const auto& unit : m_units)
        {
            m_reader.feed(unit, handler);
        }
        m_units.clear();
        return handler.snapshots;
    }

    static void expect_same(const rebuilt_snapshot& rebuilt, const snapshot& original)
    {
        expect_same_header(rebuilt, original);
        expect_same_stack(rebuilt, original);
    }

    static void expect_same_header(const rebuilt_snapshot& rebuilt,
                                   const snapshot&         original)
    {
        EXPECT_EQ(rebuilt.timestamp_ns, original.timestamp_ns);
        EXPECT_EQ(rebuilt.cpu_time_ns, original.cpu_time_ns);
        EXPECT_EQ(rebuilt.tid, k_tid);
        EXPECT_EQ(rebuilt.regs, original.regs);
        EXPECT_EQ(rebuilt.stack_addr, original.stack_base_addr);
    }

    static void expect_same_stack(const rebuilt_snapshot& rebuilt,
                                  const snapshot&         original)
    {
        ASSERT_EQ(rebuilt.stack.size(), original.stack_size);
        // Not memcmp(): a snapshot without a stack copy has a null pointer.
        const auto copied =
            std::as_bytes(std::span{ original.stack, original.stack_size });
        EXPECT_TRUE(
            std::ranges::equal(std::as_bytes(std::span{ rebuilt.stack }), copied));
    }

    /// Reads back and compares with @p written, the snapshots written since the last
    /// read.
    void expect_read_back(const std::vector<owned_snapshot>& written)
    {
        const auto rebuilt = read_back();
        ASSERT_EQ(rebuilt.size(), written.size());
        for(std::size_t i = 0; i < written.size() && !HasFatalFailure(); ++i)
        {
            expect_same(rebuilt[i], written[i]);
        }
    }

    void SetUp() override { m_framer.start(); }

    std::vector<bytes_t> m_units;
    chunk_framer         m_framer{ [this](std::span<const std::byte> unit) {
        m_units.emplace_back(unit.begin(), unit.end());
    } };
    reader                   m_reader;
    snapshot_encoder         m_encoder;
    snapshot_window          m_window;
    std::vector<record_type> m_types;
};

/// The parameter is RSP modulo 8.
class short_stack_test_interface
: public snapshot_codec_test_interface
, public ::testing::WithParamInterface<std::uint64_t>
{};

/// Checks the whole words of a stack copy of @p size bytes at @p addr.
void
expect_words_inside(std::uint64_t addr, std::uint32_t size)
{
    const word_range words{ addr, size };
    EXPECT_GE(words.begin, addr) << size;
    EXPECT_GE(words.end, words.begin) << size;
    EXPECT_LE(words.end, addr + size) << size;
    // None is left out.
    EXPECT_LT(words.begin - addr, k_word) << size;
    EXPECT_LT(addr + size - words.end, k_word) << size;
}

bytes_t
make_unit(record_type type, std::span<const std::byte> body)
{
    bytes_t unit(sizeof(chunk_header) + k_record_header_bytes + body.size());
    unit[sizeof(chunk_header)] = static_cast<std::byte>(type);
    const auto size            = static_cast<std::uint16_t>(body.size());
    std::memcpy(unit.data() + sizeof(chunk_header) + 1, &size, sizeof(size));
    std::ranges::copy(body, unit.begin() + sizeof(chunk_header) + k_record_header_bytes);
    return unit;
}

/// Whether a new reader rejects a stream that starts with @p unit.
[[nodiscard]] bool
is_rejected(const bytes_t& unit)
{
    recording_handler handler;
    try
    {
        reader{}.feed(unit, handler);
    } catch(const std::runtime_error&)
    {
        return true;
    }
    return false;
}

/// Whether the reader rejects a delta with @p delta_body after the full record
/// @p full_body.
[[nodiscard]] bool
is_rejected_after(std::span<const std::byte> full_body,
                  std::span<const std::byte> delta_body)
{
    recording_handler handler;
    reader            stream_reader;
    stream_reader.feed(make_unit(record_type::snapshot_full, full_body), handler);
    auto       unit = make_unit(record_type::snapshot_delta, delta_body);
    const auto next = std::uint64_t{ 1 };
    std::memcpy(unit.data(), &next, sizeof(next));
    try
    {
        stream_reader.feed(unit, handler);
    } catch(const std::runtime_error&)
    {
        return true;
    }
    return false;
}

/// A delta that moves the stack pointer to a new, long stack and brings none of its
/// words.
[[nodiscard]] bytes_t
delta_without_new_words()
{
    bytes_t    moved(k_regs_at + k_word);
    const auto deeper = std::uint64_t{ k_stack } + k_snapshot_bytes_below_rsp;
    const auto length = k_snapshot_stack_bytes;
    const auto mask   = std::uint32_t{ 1U << k_slot_rsp };
    std::memcpy(moved.data() + k_tid_at, &k_tid, sizeof(k_tid));
    std::memcpy(moved.data() + k_stack_size_at, &length, sizeof(length));
    std::memcpy(moved.data() + k_reg_mask_at, &mask, sizeof(mask));
    std::memcpy(moved.data() + k_regs_at, &deeper, sizeof(deeper));
    return moved;
}
}  // namespace

TEST_F(snapshot_codec_test_interface, first_is_full_then_repeat_then_delta)
{
    simulated_stack stack;
    const auto      first  = stack.make_snapshot(1);
    const auto      second = stack.make_snapshot(2);
    stack.change_words(3);
    stack.regs[0] += 1;
    const auto third = stack.make_snapshot(3);

    write(first);
    const auto repeat_size = write(second).body.size();
    const auto delta_size  = write(third).body.size();
    const auto rebuilt     = read_back();

    EXPECT_EQ(m_types,
              (std::vector{ record_type::snapshot_full, record_type::snapshot_repeat,
                            record_type::snapshot_delta }));
    EXPECT_EQ(repeat_size, snapshot_encoder::k_repeat_body_bytes);
    EXPECT_LT(delta_size, 150U);
    ASSERT_EQ(rebuilt.size(), 3U);
    expect_same(rebuilt[0], first);
    expect_same(rebuilt[1], second);
    expect_same(rebuilt[2], third);
}

TEST_F(snapshot_codec_test_interface, moved_stack_pointer_keeps_the_outer_words)
{
    simulated_stack       stack;
    const auto            first       = stack.make_snapshot(1);
    constexpr std::size_t k_step_down = 256;
    constexpr std::size_t k_step_up   = 1024;
    stack.move_to(stack.offset - k_step_down);
    const auto deeper = stack.make_snapshot(2);
    stack.move_to(stack.offset + k_step_up);
    const auto shallower = stack.make_snapshot(3);

    write(first);
    const auto deeper_size    = write(deeper).body.size();
    const auto shallower_size = write(shallower).body.size();
    const auto rebuilt        = read_back();

    EXPECT_LT(deeper_size, 256U + 64U);
    // Up to 768 bytes at the outer end were not in the window of `deeper`.
    EXPECT_LT(shallower_size, 768U + 256U + 64U);
    ASSERT_EQ(rebuilt.size(), 3U);
    expect_same(rebuilt[1], deeper);
    expect_same(rebuilt[2], shallower);
}

TEST_F(snapshot_codec_test_interface, random_walk_round_trips)
{
    constexpr std::size_t       k_snapshots = 5'000;
    constexpr std::size_t       k_batch     = 500;
    simulated_stack             stack;
    std::vector<owned_snapshot> written;
    written.reserve(k_batch);
    for(std::size_t i = 0; i < k_snapshots && !HasFatalFailure(); ++i)
    {
        random_step(stack);
        written.push_back(stack.make_snapshot(i));
        write(written.back());
        if(written.size() < k_batch)
        {
            continue;
        }
        expect_read_back(written);
        written.clear();
    }
    for(const auto type : { record_type::snapshot_full, record_type::snapshot_delta,
                            record_type::snapshot_repeat })
    {
        EXPECT_GT(std::ranges::count(m_types, type), 20) << static_cast<int>(type);
    }
}

TEST_F(snapshot_codec_test_interface, stack_of_any_size_round_trips)
{
    simulated_stack             stack;
    std::vector<owned_snapshot> written;
    // From the largest copy down to one word, then the largest again. The window wraps
    // around at a different place for each.
    for(const std::size_t size :
        { std::size_t{ k_snapshot_stack_bytes }, std::size_t{ 40'000 },
          std::size_t{ 8'192 }, std::size_t{ 2'000 }, std::size_t{ 8 },
          std::size_t{ k_snapshot_stack_bytes } })
    {
        stack.move_to(simulated_stack::k_bytes - size);
        stack.change_words(1);
        written.push_back(stack.make_snapshot(written.size()));
        ASSERT_EQ(written.back().stack_size, size);
        write(written.back());
    }

    expect_read_back(written);
}

TEST_F(snapshot_codec_test_interface, empty_stack_round_trips)
{
    const simulated_stack stack;
    auto                  first = stack.make_snapshot(1);
    first.stack_size            = 0;
    auto second                 = stack.make_snapshot(2);
    second.stack_size           = 0;

    write(first);
    write(second);
    const auto rebuilt = read_back();

    ASSERT_EQ(rebuilt.size(), 2U);
    expect_same(rebuilt[0], first);
    expect_same(rebuilt[1], second);
}

TEST_F(snapshot_codec_test_interface, snapshot_without_a_stack_copy_round_trips)
{
    const simulated_stack stack;
    const auto            before = stack.make_snapshot(1);
    auto                  empty  = stack.make_snapshot(2);
    empty.stack_size             = 0;
    empty.stack                  = nullptr;
    const auto after             = stack.make_snapshot(3);

    // Also as the first snapshot: the reader then has no memory for a stack yet.
    write(empty);
    write(before);
    write(empty);
    write(after);

    expect_read_back({ empty, before, empty, after });
}

TEST_P(short_stack_test_interface, stack_of_up_to_8_bytes_round_trips)
{
    simulated_stack stack;
    stack.move_to(stack.offset + GetParam());
    std::vector<owned_snapshot> written;
    // The empty one first: the reader then has no memory for a stack yet.
    for(std::uint32_t size = 0; size <= k_word; ++size)
    {
        auto cut       = stack.make_snapshot(written.size());
        cut.stack_size = size;
        write(cut);
        written.push_back(std::move(cut));
        // The next one then follows a snapshot with words that it could build on.
        written.push_back(stack.make_snapshot(written.size()));
        write(written.back());
    }

    expect_read_back(written);
}

INSTANTIATE_TEST_SUITE_P(snapshot_codec, short_stack_test_interface,
                         ::testing::Range<std::uint64_t>(0, k_word),
                         [](const auto& tested) {
                             return "rsp_modulo_8_is_" + std::to_string(tested.param);
                         });

TEST_F(snapshot_codec_test_interface, empty_stack_round_trips_when_its_address_wraps)
{
    // A program may use RSP as a plain register. For the last 7 values below the
    // distance, the address of the copy is less than a word below 2^64.
    constexpr std::uint64_t k_first_rsp = k_snapshot_bytes_below_rsp - k_word + 1;

    const simulated_stack       stack;
    std::vector<owned_snapshot> written;
    for(auto rsp = k_first_rsp; rsp < k_snapshot_bytes_below_rsp; ++rsp)
    {
        auto empty             = stack.make_snapshot(written.size());
        empty.regs[k_slot_rsp] = rsp;
        empty.stack_base_addr  = stack_copy_begin(rsp);
        empty.stack_size       = 0;
        write(empty);
        written.push_back(std::move(empty));
        // The next one then follows a snapshot with words that it could build on.
        written.push_back(stack.make_snapshot(written.size()));
        write(written.back());
    }

    expect_read_back(written);
}

TEST(snapshot_codec_word_range_test, whole_words_are_inside_the_stack_copy)
{
    constexpr std::uint32_t k_longest = 3 * k_word;

    for(auto addr = k_stack; addr < k_stack + k_word; ++addr)
    {
        for(std::uint32_t size = 0; size <= k_longest; ++size)
        {
            expect_words_inside(addr, size);
        }
    }
}

TEST_F(snapshot_codec_test_interface, reader_rejects_malformed_snapshots)
{
    simulated_stack stack;
    const auto      full      = m_encoder.encode(m_window, k_tid, stack.make_snapshot(1));
    const auto      full_body = bytes_t{ full.body.begin(), full.body.end() };
    stack.change_words(2);
    stack.regs[0] += 1;
    const auto delta       = m_encoder.encode(m_window, k_tid, stack.make_snapshot(2));
    const auto delta_body  = bytes_t{ delta.body.begin(), delta.body.end() };
    const auto repeat      = m_encoder.encode(m_window, k_tid, stack.make_snapshot(3));
    const auto repeat_body = bytes_t{ repeat.body.begin(), repeat.body.end() };
    ASSERT_EQ(delta.type, record_type::snapshot_delta);
    ASSERT_EQ(repeat.type, record_type::snapshot_repeat);

    // Nothing before them to build on.
    EXPECT_TRUE(is_rejected(make_unit(record_type::snapshot_delta, delta_body)));
    EXPECT_TRUE(is_rejected(make_unit(record_type::snapshot_repeat, repeat_body)));
    // Cut short, too long, a stack longer than the copy can be.
    const auto whole = std::span{ full_body };
    EXPECT_FALSE(is_rejected(make_unit(record_type::snapshot_full, whole)));
    EXPECT_TRUE(is_rejected(
        make_unit(record_type::snapshot_full, whole.first(whole.size() - 1))));
    auto longer = full_body;
    longer.push_back(std::byte{ 0 });
    EXPECT_TRUE(is_rejected(make_unit(record_type::snapshot_full, longer)));
    auto       huge = full_body;
    const auto size = k_snapshot_stack_bytes + 8;
    std::memcpy(huge.data() + k_stack_size_at, &size, sizeof(size));
    EXPECT_TRUE(is_rejected(make_unit(record_type::snapshot_full, huge)));

    // A run outside the stack, and a delta that leaves new words out.
    EXPECT_FALSE(is_rejected_after(whole, delta_body));
    auto       outside = delta_body;
    const auto run_at = std::size_t{ k_regs_at + k_word };  // the prefix and one register
    const auto index  = std::uint16_t{ 0xFFFF };
    std::memcpy(outside.data() + run_at, &index, sizeof(index));
    EXPECT_TRUE(is_rejected_after(whole, outside));
    EXPECT_TRUE(is_rejected_after(whole, delta_without_new_words()));
}
}  // namespace rocprofsys::services::callstack
