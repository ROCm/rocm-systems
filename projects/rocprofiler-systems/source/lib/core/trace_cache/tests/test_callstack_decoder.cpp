// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common/path.hpp"
#include "core/trace_cache/callstack_decoder.hpp"
#include "core/trace_cache/sample_type.hpp"
#include "services/callstack/dl_module_watcher.hpp"
#include "services/callstack/records.hpp"
#include "services/callstack/tests/captured_stack.hpp"
#include "services/callstack/tests/elf_file.hpp"

#include "stream_writer.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <search.h>
#include <sys/ucontext.h>
#include <ucontext.h>

namespace rocprofsys::trace_cache
{
namespace
{
using services::callstack::capture_stack;
using services::callstack::captured_stack;
using services::callstack::module_info;
using services::callstack::symbols::elf_file;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::EndsWith;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

constexpr std::uint32_t k_tid       = 7;
constexpr std::uint32_t k_other_tid = 8;
constexpr std::uint64_t k_address   = 0x1234'abcd;
constexpr std::uint64_t k_base      = 0x7f00'0040'0000;
// An address inside a library at k_base, and where the function there starts in its file.
constexpr std::uint64_t k_offset   = 0x100;
constexpr std::uint64_t k_function = 0x3100;
// Sample times, ascending.
constexpr std::uint64_t k_t1000 = 1000;
constexpr std::uint64_t k_t1500 = 1500;
constexpr std::uint64_t k_t2000 = 2000;
constexpr std::uint64_t k_t2600 = 2600;
constexpr std::uint64_t k_t3000 = 3000;
constexpr std::uint64_t k_t3500 = 3500;
constexpr std::uint64_t k_t4000 = 4000;
constexpr std::uint64_t k_t5000 = 5000;
constexpr std::uint64_t k_t6000 = 6000;
constexpr std::uint64_t k_t7000 = 7000;
// The CPU time of the first sample in decode_own_stack().
constexpr std::uint64_t k_first_cpu_time_ns = 100;

/// A slice that owns its strings.
struct slice
{
    std::uint64_t tid = 0;
    std::string   track_name;
    std::string   name;
    std::uint64_t start = 0;
    std::uint64_t end   = 0;
    std::string   category;
    std::string   call_stack;
};

/// Thread and time of a slice.
struct span_of_thread
{
    std::uint64_t tid   = 0;
    std::uint64_t start = 0;
    std::uint64_t end   = 0;

    bool operator==(const span_of_thread&) const = default;
};

std::vector<span_of_thread>
times_of(const std::vector<slice>& slices)
{
    std::vector<span_of_thread> times;
    times.reserve(slices.size());
    for(const auto& entry : slices)
    {
        times.push_back({ .tid = entry.tid, .start = entry.start, .end = entry.end });
    }
    return times;
}

std::vector<std::string>
names_of(const std::vector<slice>& slices)
{
    std::vector<std::string> names;
    names.reserve(slices.size());
    for(const auto& entry : slices)
    {
        names.push_back(entry.name);
    }
    return names;
}

/// The file name of the module of a slice's frame.
std::string
file_name_of(const slice& entry)
{
    return path::filename(
        nlohmann::json::parse(entry.call_stack).at("file").get<std::string>());
}

bool
is_libc(const slice& entry)
{
    return file_name_of(entry).starts_with("libc.");
}

/// Whether there are frames of libc, and only of libc, between search_and_capture() and
/// the innermost frame.
bool
has_libc_below_the_caller(const std::vector<slice>& slices)
{
    const auto caller = std::ranges::find_if(slices, [](const slice& entry) {
        return entry.name.find("search_and_capture") != std::string::npos;
    });
    return slices.end() - caller > 2 &&
           std::all_of(caller + 1, slices.end() - 1, is_libc);
}

/// The library at @p path, loaded at k_base.
module_info
loaded_at_base(std::string path)
{
    return { .base_va     = k_base,
             .size        = elf_file::k_code_size,
             .file_offset = elf_file::k_code_offset,
             .path        = std::move(path) };
}

// The asm statement after each call keeps it from becoming a tail call.
__attribute__((noinline)) void
chain_inner(captured_stack& captured)
{
    ucontext_t context{};
    getcontext(&context);
    captured = capture_stack(context);
    asm volatile("" ::: "memory");
}

__attribute__((noinline)) void
chain_middle(captured_stack& captured)
{
    chain_inner(captured);
    asm volatile("" ::: "memory");
}

__attribute__((noinline)) void
chain_outer(captured_stack& captured)
{
    chain_middle(captured);
    asm volatile("" ::: "memory");
}

__attribute__((noinline)) int
capture_in_comparator(const void* key, const void* /*element*/)
{
    // lfind passes the key through; it is the caller's captured_stack, which is not
    // const.
    auto& captured =
        *const_cast<captured_stack*>(static_cast<const captured_stack*>(key));
    ucontext_t context{};
    getcontext(&context);
    captured = capture_stack(context);
    asm volatile("" ::: "memory");
    return 0;
}

/// A stack with frames of libc between two functions of this test.
// lfind, not qsort_r: ASan and TSan intercept qsort_r and put their own frame between.
__attribute__((noinline)) void
search_and_capture(captured_stack& captured)
{
    std::size_t count = 1;
    ::lfind(&captured, &captured, &count, sizeof(captured), &capture_in_comparator);
    asm volatile("" ::: "memory");
}

class callstack_decoder_test_interface : public ::testing::Test
{
protected:
    void build(std::vector<std::string> skipped_module_prefixes = {})
    {
        m_decoder = std::make_unique<callstack_decoder>(
            [this](const backtrace_region_sample& sample) {
                m_slices.push_back({ .tid        = sample.thread_id,
                                     .track_name = std::string{ sample.track_name },
                                     .name       = std::string{ sample.name },
                                     .start      = sample.start_timestamp,
                                     .end        = sample.end_timestamp,
                                     .category   = std::string{ sample.category },
                                     .call_stack = std::string{ sample.call_stack } });
            },
            std::move(skipped_module_prefixes));
    }

    /// Feeds what was written since the last call; returns the slices that it gave.
    std::vector<slice> decode()
    {
        m_slices.clear();
        for(const auto& chunk : m_stream.take_chunks())
        {
            m_decoder->feed(chunk);
        }
        return m_slices;
    }

    /// Decodes two samples of @p captured, with the modules of this process, and checks
    /// that both draw the same frames. Returns the slices of the second one.
    std::vector<slice> decode_own_stack(const captured_stack&    captured,
                                        std::vector<std::string> skipped = {})
    {
        build(std::move(skipped));
        testing::stream_writer stream;
        const auto             list = services::callstack::dl_module_watcher{}.snapshot();
        stream.modules(list);
        m_first_ns  = list.timestamp_ns + 1;
        m_second_ns = list.timestamp_ns + 2;
        stream.snapshot(k_tid, m_first_ns, captured, k_first_cpu_time_ns);
        stream.snapshot(k_tid, m_second_ns, captured);
        m_slices.clear();
        for(const auto& chunk : stream.take_chunks())
        {
            m_decoder->feed(chunk);
        }

        auto first = m_slices;
        std::erase_if(first,
                      [this](const slice& entry) { return entry.end != m_first_ns; });
        auto second = m_slices;
        std::erase_if(second,
                      [this](const slice& entry) { return entry.end != m_second_ns; });
        EXPECT_EQ(names_of(first), names_of(second));
        const std::vector<span_of_thread> first_times(
            second.size(), { .tid   = k_tid,
                             .start = m_first_ns - k_first_cpu_time_ns,
                             .end   = m_first_ns });
        EXPECT_EQ(times_of(first), first_times);
        return second;
    }

    testing::stream_writer             m_stream;
    std::unique_ptr<callstack_decoder> m_decoder;
    std::vector<slice>                 m_slices;
    std::uint64_t                      m_first_ns  = 0;
    std::uint64_t                      m_second_ns = 0;
};

TEST_F(callstack_decoder_test_interface,
       thread_with_one_sample_gives_one_slice_of_its_cpu_time)
{
    constexpr std::uint64_t k_cpu_time = 300;
    build();

    m_stream.snapshot(k_tid, k_t1000, k_address, k_cpu_time);

    EXPECT_THAT(times_of(decode()),
                ElementsAre(span_of_thread{ k_tid, k_t1000 - k_cpu_time, k_t1000 }));
}

TEST_F(callstack_decoder_test_interface, later_slice_starts_at_the_previous_sample)
{
    build();

    m_stream.snapshot(k_tid, k_t1000, k_address);
    EXPECT_THAT(times_of(decode()), ElementsAre(span_of_thread{ k_tid, 0, k_t1000 }));

    m_stream.snapshot(k_tid, k_t2000, k_address);
    const auto second = decode();
    ASSERT_THAT(times_of(second), ElementsAre(span_of_thread{ k_tid, k_t1000, k_t2000 }));
    EXPECT_EQ(second.front().track_name, "Thread 7");
    EXPECT_EQ(second.front().category, "timer_sampling");

    m_stream.snapshot(k_tid, k_t3500, k_address);
    EXPECT_THAT(times_of(decode()),
                ElementsAre(span_of_thread{ k_tid, k_t2000, k_t3500 }));
}

TEST_F(callstack_decoder_test_interface, threads_are_independent)
{
    build();

    m_stream.snapshot(k_tid, k_t1000, k_address);
    m_stream.snapshot(k_other_tid, k_t1500, k_address);
    m_stream.snapshot(k_tid, k_t2000, k_address);
    m_stream.snapshot(k_other_tid, k_t2600, k_address);

    const auto slices = decode();
    ASSERT_THAT(times_of(slices),
                ElementsAre(span_of_thread{ k_tid, 0, k_t1000 },
                            span_of_thread{ k_other_tid, 0, k_t1500 },
                            span_of_thread{ k_tid, k_t1000, k_t2000 },
                            span_of_thread{ k_other_tid, k_t1500, k_t2600 }));
    EXPECT_EQ(slices.back().track_name, "Thread 8");
}

TEST_F(callstack_decoder_test_interface, a_wait_stays_empty)
{
    constexpr std::uint64_t k_cpu_time = 3'000'000;
    // Shorter than a tick of any kernel (at least 1 ms): it shows too.
    constexpr std::uint64_t k_wait   = 500'000;
    constexpr std::uint64_t k_first  = k_t1000 + k_cpu_time;
    constexpr std::uint64_t k_second = k_first + k_cpu_time;
    constexpr std::uint64_t k_third  = k_second + k_wait + k_cpu_time;
    constexpr std::uint64_t k_fourth = k_third + (3 * k_cpu_time);
    build();

    m_stream.snapshot(k_tid, k_first, k_address, k_cpu_time);
    m_stream.snapshot(k_tid, k_second, k_address, k_cpu_time);
    m_stream.snapshot(k_tid, k_third, k_address, k_cpu_time);
    // A late sample.
    m_stream.snapshot(k_tid, k_fourth, k_address, 3 * k_cpu_time);

    EXPECT_THAT(times_of(decode()),
                ElementsAre(span_of_thread{ k_tid, k_t1000, k_first },
                            span_of_thread{ k_tid, k_first, k_second },
                            span_of_thread{ k_tid, k_second + k_wait, k_third },
                            span_of_thread{ k_tid, k_third, k_fourth }));
}

TEST_F(callstack_decoder_test_interface,
       frames_come_outermost_first_with_the_same_start_and_end)
{
    captured_stack captured;
    chain_outer(captured);

    const auto slices = decode_own_stack(captured);

    ASSERT_GE(slices.size(), 4U);
    const auto names = names_of(slices);
    const auto size  = names.size();
    EXPECT_THAT(names[size - 1], HasSubstr("chain_inner"));
    EXPECT_THAT(names[size - 2], HasSubstr("chain_middle"));
    EXPECT_THAT(names[size - 3], HasSubstr("chain_outer"));
    EXPECT_THAT(names[size - 4], HasSubstr("TestBody"));
    // Nothing is cut off at the outer end.
    EXPECT_THAT(names, Contains("main"));
    EXPECT_EQ(names.front(), "_start");
    const std::vector<span_of_thread> expected(
        size, { .tid = k_tid, .start = m_first_ns, .end = m_second_ns });
    EXPECT_EQ(times_of(slices), expected);
}

TEST_F(callstack_decoder_test_interface,
       skipped_module_loses_its_frames_and_the_frames_around_them_stay)
{
    captured_stack captured;
    search_and_capture(captured);
    ASSERT_FALSE(captured.stack.empty());

    const auto all  = decode_own_stack(captured);
    const auto kept = decode_own_stack(captured, { "no-such-library", "libc." });
    // Only the start of a file name counts.
    const auto mid_name = decode_own_stack(captured, { "ibc." });

    ASSERT_TRUE(has_libc_below_the_caller(all));
    EXPECT_THAT(all.back().name, HasSubstr("capture_in_comparator"));

    auto expected = all;
    std::erase_if(expected, is_libc);
    EXPECT_EQ(names_of(kept), names_of(expected));
    ASSERT_GE(kept.size(), 2U);
    EXPECT_THAT(kept[kept.size() - 2].name, HasSubstr("search_and_capture"));
    EXPECT_THAT(kept.back().name, HasSubstr("capture_in_comparator"));
    EXPECT_EQ(names_of(mid_name), names_of(all));
}

TEST_F(callstack_decoder_test_interface,
       address_without_a_module_is_named_by_its_number_in_the_call_stack_json)
{
    build();

    m_stream.snapshot(k_tid, k_t1000, k_address);
    m_stream.snapshot(k_tid, k_t2000, k_address);
    const auto slices = decode();

    ASSERT_THAT(names_of(slices), ElementsAre("0x1234abcd", "0x1234abcd"));
    EXPECT_EQ(nlohmann::json::parse(slices.front().call_stack),
              (nlohmann::json{
                  { "name", "0x1234abcd" }, { "pc", "1234ABCD" }, { "file", "" } }));
}

TEST_F(callstack_decoder_test_interface, text_that_is_not_utf8_is_replaced_in_the_json)
{
    // A symbol and a path, each with a byte that no UTF-8 text holds.
    const elf_file library{
        { { .name = "bad\xff", .address = k_function, .size = 0x10 } }
    };
    const std::string missing = "/no/such/\xff.so";
    build();
    auto other    = loaded_at_base(missing);
    other.base_va = k_base + elf_file::k_code_size;
    m_stream.modules(
        { .timestamp_ns = 1, .modules = { loaded_at_base(library.path()), other } });

    for(const std::uint64_t time : { k_t1000, k_t2000 })
    {
        m_stream.snapshot(k_tid, time, k_base + k_offset);
    }
    for(const std::uint64_t time : { k_t3000, k_t4000 })
    {
        m_stream.snapshot(k_other_tid, time, other.base_va + k_offset);
    }
    const auto slices = decode();

    ASSERT_THAT(names_of(slices),
                ElementsAre("bad\xff", "bad\xff", "0x7f0000401100", "0x7f0000401100"));
    const auto symbol = nlohmann::json::parse(slices.front().call_stack);
    EXPECT_EQ(symbol.at("name"), "bad\uFFFD");
    EXPECT_EQ(symbol.at("file"), library.path());
    EXPECT_EQ(nlohmann::json::parse(slices.back().call_stack).at("file"),
              "/no/such/\uFFFD.so");
}

TEST_F(callstack_decoder_test_interface,
       library_replaced_at_one_address_gets_its_own_name)
{
    // Two libraries with another function at the same place.
    const elf_file first{ { { .name = "before", .address = k_function, .size = 0x10 } } };
    const elf_file second{ { { .name = "after", .address = k_function, .size = 0x10 } } };
    build();
    m_stream.modules({ .timestamp_ns = 1, .modules = { loaded_at_base(first.path()) } });
    m_stream.snapshot(k_tid, k_t1000, k_base + k_offset);
    m_stream.snapshot(k_tid, k_t2000, k_base + k_offset);
    ASSERT_THAT(names_of(decode()), ElementsAre("before", "before"));

    m_stream.unload(k_t3000, loaded_at_base(first.path()));
    m_stream.snapshot(k_tid, k_t3500, k_base + k_offset);
    EXPECT_THAT(names_of(decode()), ElementsAre("0x7f0000400100"));

    m_stream.load(k_t4000, loaded_at_base(second.path()));
    m_stream.snapshot(k_tid, k_t5000, k_base + k_offset);
    const auto replaced = decode();
    ASSERT_THAT(names_of(replaced), ElementsAre("after"));
    EXPECT_EQ(nlohmann::json::parse(replaced.front().call_stack).at("file"),
              second.path());

    // The same file at another base that still covers the address, and no sample between
    // the unload and the load.
    auto moved    = loaded_at_base(second.path());
    moved.base_va = k_base - elf_file::k_code_size;
    moved.size    = 2 * elf_file::k_code_size;
    m_stream.unload(k_t6000, loaded_at_base(second.path()));
    m_stream.load(k_t6000, moved);
    m_stream.snapshot(k_tid, k_t7000, k_base + k_offset);
    EXPECT_THAT(names_of(decode()), ElementsAre(EndsWith("+0x2100")));

    // A thread whose samples from before the replacement come after it in the stream.
    m_stream.snapshot(k_other_tid, k_t1500, k_base + k_offset);
    m_stream.snapshot(k_other_tid, k_t2600, k_base + k_offset);
    EXPECT_THAT(names_of(decode()), ElementsAre("before", "before"));
}

TEST_F(callstack_decoder_test_interface,
       module_at_the_same_base_with_another_file_offset_gets_its_own_name)
{
    constexpr std::uint64_t k_shift = 0x100;

    const elf_file library{
        { { .name = "before", .address = k_function, .size = 0x10 },
          { .name = "after", .address = k_function + k_shift, .size = 0x10 } }
    };
    auto shifted = loaded_at_base(library.path());
    shifted.file_offset += k_shift;
    build();
    m_stream.modules(
        { .timestamp_ns = 1, .modules = { loaded_at_base(library.path()) } });
    m_stream.snapshot(k_tid, k_t1000, k_base + k_offset);
    m_stream.snapshot(k_tid, k_t2000, k_base + k_offset);
    ASSERT_THAT(names_of(decode()), ElementsAre("before", "before"));

    m_stream.unload(k_t3000, loaded_at_base(library.path()));
    m_stream.load(k_t4000, shifted);
    m_stream.snapshot(k_tid, k_t5000, k_base + k_offset);

    EXPECT_THAT(names_of(decode()), ElementsAre("after"));
}

TEST_F(callstack_decoder_test_interface,
       library_loaded_where_a_skipped_one_was_is_not_skipped)
{
    const elf_file first{ { { .name = "before", .address = k_function, .size = 0x10 } } };
    const elf_file second{ { { .name = "after", .address = k_function, .size = 0x10 } } };
    build({ path::filename(first.path()) });
    m_stream.modules({ .timestamp_ns = 1, .modules = { loaded_at_base(first.path()) } });
    m_stream.snapshot(k_tid, k_t1000, k_base + k_offset);
    m_stream.snapshot(k_tid, k_t2000, k_base + k_offset);
    EXPECT_THAT(decode(), IsEmpty());

    m_stream.unload(k_t3000, loaded_at_base(first.path()));
    m_stream.load(k_t4000, loaded_at_base(second.path()));
    m_stream.snapshot(k_tid, k_t5000, k_base + k_offset);
    EXPECT_THAT(names_of(decode()), ElementsAre("after"));
}

TEST_F(callstack_decoder_test_interface, malformed_chunk_throws)
{
    build();
    m_stream.snapshot(k_tid, k_t1000, k_address);
    const auto first = m_stream.take_chunks();
    m_stream.snapshot(k_tid, k_t2000, k_address);
    const auto second = m_stream.take_chunks();
    ASSERT_EQ(first.size(), 1U);
    ASSERT_EQ(second.size(), 1U);

    // The second chunk without the first.
    EXPECT_THROW(m_decoder->feed(second.front()), std::runtime_error);

    // A chunk cut short gives the slices of the whole records before the cut.
    build();
    testing::stream_writer stream;
    for(const std::uint64_t time : { k_t1000, k_t2000, k_t3000 })
    {
        stream.snapshot(k_tid, time, k_address);
    }
    auto cut = stream.take_chunks().at(0);
    cut.bytes.pop_back();
    EXPECT_THROW(m_decoder->feed(cut), std::runtime_error);
    EXPECT_THAT(times_of(m_slices),
                ElementsAre(span_of_thread{ k_tid, 0, k_t1000 },
                            span_of_thread{ k_tid, k_t1000, k_t2000 }));
}

}  // namespace
}  // namespace rocprofsys::trace_cache
