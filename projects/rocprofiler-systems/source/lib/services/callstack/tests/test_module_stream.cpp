// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/callstack/chunk_framer.hpp"
#include "services/callstack/reader.hpp"
#include "services/callstack/records.hpp"
#include "services/callstack/tests/mock_record_handler.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace rocprofsys::services::callstack
{
namespace
{
using ::testing::_;
using ::testing::InSequence;
using ::testing::SaveArg;
using ::testing::StrictMock;

using bytes_t = std::vector<std::byte>;

// u64 base_va, size, file_offset and u32 path length, before the path.
constexpr std::size_t k_module_fixed_bytes = 28;
// u64 timestamp_ns and u32 module count, before the modules of a MAPS_INIT.
constexpr std::size_t k_init_prefix_bytes = 12;
// u64 timestamp_ns and u8 op, before the module of a MAPS_DELTA.
constexpr std::size_t k_delta_prefix_bytes = 9;

void
expect_equal(const module_info& actual, const module_info& expected)
{
    EXPECT_EQ(actual.base_va, expected.base_va);
    EXPECT_EQ(actual.size, expected.size);
    EXPECT_EQ(actual.file_offset, expected.file_offset);
    EXPECT_EQ(actual.path, expected.path);
}

void
expect_equal(const maps_delta_record& actual, const maps_delta_record& expected)
{
    EXPECT_EQ(actual.timestamp_ns, expected.timestamp_ns);
    EXPECT_EQ(actual.operation, expected.operation);
    expect_equal(actual.module, expected.module);
}

module_info
numbered_module(std::uint64_t number, std::size_t path_length)
{
    constexpr std::uint64_t k_stride = 0x10000;
    std::string             path     = "/lib/" + std::to_string(number) + "/";
    path.resize(path_length, 'x');
    return { .base_va     = number * k_stride,
             .size        = number + 1,
             .file_offset = number + 2,
             .path        = path };
}

/// A framer whose sink keeps one unit per call, as the cache file does. On the heap: the
/// framer holds a 1 MiB chunk.
class module_stream_test_interface : public ::testing::Test
{
protected:
    void SetUp() override { m_framer->start(); }

    void read_all()
    {
        reader decoder;
        for(const auto& unit : m_units)
        {
            decoder.feed(unit, m_handler);
        }
    }

    std::vector<bytes_t>          m_units;
    std::unique_ptr<chunk_framer> m_framer =
        std::make_unique<chunk_framer>([this](std::span<const std::byte> unit) {
            m_units.emplace_back(unit.begin(), unit.end());
        });
    StrictMock<mock_record_handler> m_handler;
};

/// Bytes of a unit, written field by field, so that they can be wrong.
class byte_writer
{
public:
    template <typename T>
    byte_writer& put(T value)
    {
        const auto end = m_bytes.size();
        m_bytes.resize(end + sizeof(T));
        std::memcpy(m_bytes.data() + end, &value, sizeof(T));
        return *this;
    }

    byte_writer& put(std::string_view text)
    {
        for(const char letter : text)
        {
            m_bytes.push_back(static_cast<std::byte>(letter));
        }
        return *this;
    }

    byte_writer& put(const bytes_t& bytes)
    {
        m_bytes.insert(m_bytes.end(), bytes.begin(), bytes.end());
        return *this;
    }

    [[nodiscard]] const bytes_t& bytes() const { return m_bytes; }

private:
    bytes_t m_bytes;
};

/// A module entry that names a path of @p path_length bytes and carries @p path.
bytes_t
module_entry(std::string_view path, std::uint32_t path_length)
{
    byte_writer entry;
    entry.put(std::uint64_t{ 1 }).put(std::uint64_t{ 2 }).put(std::uint64_t{ 3 });
    entry.put(path_length).put(path);
    return entry.bytes();
}

bytes_t
module_entry(std::string_view path)
{
    return module_entry(path, static_cast<std::uint32_t>(path.size()));
}

bytes_t
init_body(std::uint32_t module_count, const bytes_t& entries)
{
    byte_writer body;
    body.put(std::uint64_t{ 1 }).put(module_count).put(entries);
    return body.bytes();
}

bytes_t
delta_body(std::uint8_t operation, const bytes_t& entry)
{
    byte_writer body;
    body.put(std::uint64_t{ 1 }).put(operation).put(entry);
    return body.bytes();
}

/// The first unit of a stream with one record.
bytes_t
unit_of(record_type type, const bytes_t& body)
{
    byte_writer unit;
    unit.put(std::uint64_t{ 0 });
    unit.put(static_cast<std::uint8_t>(type));
    unit.put(static_cast<std::uint16_t>(body.size())).put(body);
    return unit.bytes();
}

bytes_t
shortened(bytes_t bytes, std::size_t size)
{
    bytes.resize(size);
    return bytes;
}

bytes_t
extended(bytes_t bytes)
{
    bytes.push_back(std::byte{ 0 });
    return bytes;
}

struct malformed_input
{
    std::string_view name;
    bytes_t          unit;
    std::string_view broken_rule;

    friend std::ostream& operator<<(std::ostream& out, const malformed_input& input)
    {
        return out << input.name;
    }
};

/// The message of the std::runtime_error that the unit is rejected with, or nothing.
std::string
rejection_of(const bytes_t& unit, record_handler_interface& handler)
{
    try
    {
        reader{}.feed(unit, handler);
    } catch(const std::runtime_error& error)
    {
        return error.what();
    }
    return {};
}

struct handler_error : std::exception
{};

struct sink_error : std::exception
{};

/// A started framer, on the heap: it holds a 1 MiB chunk.
std::unique_ptr<chunk_framer>
framer_with_failing_sink()
{
    auto framer = std::make_unique<chunk_framer>(
        [](std::span<const std::byte>) { throw sink_error{}; });
    framer->start();
    return framer;
}

template <typename Call>
bool
throws_sink_error(const Call& call)
{
    try
    {
        call();
    } catch(const sink_error&)
    {
        return true;
    }
    return false;
}

/// Writes records until more than a chunk of them is written.
void
write_more_than_a_chunk(chunk_framer& framer)
{
    constexpr std::size_t   k_path_length = 60'000;
    const maps_delta_record large{ .timestamp_ns = 1,
                                   .operation    = maps_delta_record::op::add,
                                   .module       = numbered_module(1, k_path_length) };
    for(std::size_t written = 0; written <= k_chunk_bytes; written += k_path_length)
    {
        framer.write(large);
    }
}

std::vector<malformed_input>
malformed_inputs()
{
    constexpr std::uint8_t k_unknown_type = 0x7f;
    constexpr std::uint8_t k_unknown_op   = 2;
    // Leaves fewer bytes for the second entry than its fixed part needs.
    constexpr std::size_t k_long_path  = 40;
    constexpr std::size_t k_short_rest = 20;

    const auto entry = module_entry("/a");
    const auto init  = init_body(1, entry);
    const auto delta = delta_body(0, entry);
    const auto valid = unit_of(record_type::maps_delta, delta);

    byte_writer wrong_seq;
    wrong_seq.put(std::uint64_t{ 1 });

    auto       two_entries = module_entry(std::string(k_long_path, 'p'));
    const auto rest_bytes  = bytes_t(k_short_rest);
    two_entries.insert(two_entries.end(), rest_bytes.begin(), rest_bytes.end());

    auto past_end = valid;
    past_end.pop_back();

    return {
        { .name        = "unit_shorter_than_the_chunk_header",
          .unit        = bytes_t(sizeof(chunk_header) - 1),
          .broken_rule = "shorter than its 8-byte chunk header" },
        { .name        = "chunk_out_of_sequence",
          .unit        = wrong_seq.bytes(),
          .broken_rule = "chunk 1 out of sequence" },
        { .name        = "too_few_bytes_for_a_record_header",
          .unit        = shortened(unit_of(record_type::maps_delta, delta),
                                   sizeof(chunk_header) + 2),
          .broken_rule = "too few for a record header" },
        { .name        = "record_runs_past_the_chunk_end",
          .unit        = past_end,
          .broken_rule = "runs past the chunk end" },
        { .name        = "unknown_record_type",
          .unit        = unit_of(static_cast<record_type>(k_unknown_type), delta),
          .broken_rule = "unknown record type 127" },
        { .name = "maps_init_shorter_than_its_prefix",
          .unit =
              unit_of(record_type::maps_init, shortened(init, k_init_prefix_bytes - 1)),
          .broken_rule = "MAPS_INIT body is 11 bytes" },
        { .name        = "maps_init_lists_too_many_modules",
          .unit        = unit_of(record_type::maps_init, init_body(2, entry)),
          .broken_rule = "more than its 42 bytes can hold" },
        { .name        = "maps_init_module_entry_is_cut",
          .unit        = unit_of(record_type::maps_init, init_body(2, two_entries)),
          .broken_rule = "module entry needs 28 bytes, 20 are left" },
        { .name = "maps_init_path_is_cut",
          .unit = unit_of(record_type::maps_init, init_body(1, module_entry("/a", 3))),
          .broken_rule = "module path of 3 bytes, 2 are left" },
        { .name        = "maps_init_has_bytes_after_its_last_module",
          .unit        = unit_of(record_type::maps_init, extended(init)),
          .broken_rule = "MAPS_INIT has 1 bytes after its last module" },
        { .name        = "maps_delta_shorter_than_its_prefix",
          .unit        = unit_of(record_type::maps_delta,
                                 shortened(delta, k_delta_prefix_bytes - 1)),
          .broken_rule = "MAPS_DELTA body is 8 bytes" },
        { .name = "maps_delta_op_is_unknown",
          .unit = unit_of(record_type::maps_delta, delta_body(k_unknown_op, entry)),
          .broken_rule = "MAPS_DELTA op 2 is neither" },
        { .name = "maps_delta_module_entry_is_cut",
          .unit =
              unit_of(record_type::maps_delta,
                      shortened(delta, k_delta_prefix_bytes + k_module_fixed_bytes - 1)),
          .broken_rule = "module entry needs 28 bytes, 27 are left" },
        { .name = "maps_delta_path_is_cut",
          .unit = unit_of(record_type::maps_delta, delta_body(1, module_entry("/a", 3))),
          .broken_rule = "module path of 3 bytes, 2 are left" },
        { .name        = "maps_delta_has_bytes_after_its_module",
          .unit        = unit_of(record_type::maps_delta, extended(delta)),
          .broken_rule = "MAPS_DELTA has 1 bytes after its module" },
    };
}

class malformed_unit_test_interface : public ::testing::TestWithParam<malformed_input>
{};
}  // namespace

TEST_F(module_stream_test_interface, module_records_keep_their_fields_and_order)
{
    constexpr std::uint64_t k_init_ns = 111;
    constexpr std::uint64_t k_add_ns  = 222;
    constexpr std::uint64_t k_gone_ns = 333;

    const maps_init_record init{
        .timestamp_ns = k_init_ns,
        .modules      = { numbered_module(1, 20),
                          { .base_va = 7, .size = 8, .file_offset = 9, .path = "" } }
    };
    const maps_delta_record added{ .timestamp_ns = k_add_ns,
                                   .operation    = maps_delta_record::op::add,
                                   .module       = numbered_module(2, 30) };
    const maps_delta_record removed{ .timestamp_ns = k_gone_ns,
                                     .operation    = maps_delta_record::op::remove,
                                     .module       = numbered_module(3, 40) };
    m_framer->write(init);
    m_framer->write(added);
    m_framer->write(removed);
    m_framer->flush();

    maps_init_record  received_init;
    maps_delta_record received_add;
    maps_delta_record received_remove;
    const InSequence  in_order;
    EXPECT_CALL(m_handler, on_maps_init(_)).WillOnce(SaveArg<0>(&received_init));
    EXPECT_CALL(m_handler, on_maps_delta(_)).WillOnce(SaveArg<0>(&received_add));
    EXPECT_CALL(m_handler, on_maps_delta(_)).WillOnce(SaveArg<0>(&received_remove));
    read_all();

    EXPECT_EQ(received_init.timestamp_ns, k_init_ns);
    ASSERT_EQ(received_init.modules.size(), init.modules.size());
    expect_equal(received_init.modules[0], init.modules[0]);
    expect_equal(received_init.modules[1], init.modules[1]);
    expect_equal(received_add, added);
    expect_equal(received_remove, removed);
}

TEST_F(module_stream_test_interface, module_list_above_64_kib_is_split_and_complete)
{
    constexpr std::uint64_t k_timestamp_ns = 444;
    constexpr std::size_t   k_modules      = 300;
    constexpr std::size_t   k_path_length  = 500;

    maps_init_record sent{ .timestamp_ns = k_timestamp_ns, .modules = {} };
    for(std::size_t i = 0; i < k_modules; ++i)
    {
        sent.modules.push_back(numbered_module(i, k_path_length));
    }
    m_framer->write_split(sent);
    m_framer->flush();

    std::size_t              records = 0;
    std::vector<module_info> received;
    EXPECT_CALL(m_handler, on_maps_init(_))
        .WillRepeatedly([&](const maps_init_record& record) {
            ++records;
            EXPECT_EQ(record.timestamp_ns, k_timestamp_ns);
            received.insert(received.end(), record.modules.begin(), record.modules.end());
        });
    read_all();

    // 124 entries of 528 bytes fill one record.
    EXPECT_EQ(records, 3U);
    ASSERT_EQ(received.size(), sent.modules.size());
    for(std::size_t i = 0; i < received.size(); ++i)
    {
        expect_equal(received[i], sent.modules[i]);
    }
}

TEST_F(module_stream_test_interface, more_than_a_chunk_goes_into_numbered_units)
{
    constexpr std::size_t k_path_length  = 1000;
    constexpr std::size_t k_record_bytes = k_record_header_bytes + k_delta_prefix_bytes +
                                           k_module_fixed_bytes + k_path_length;
    constexpr std::size_t k_per_unit =
        (k_chunk_bytes - sizeof(chunk_header)) / k_record_bytes;
    // Two full units and one with the rest.
    constexpr std::size_t k_in_last = 10;
    constexpr std::size_t k_records = (2 * k_per_unit) + k_in_last;

    for(std::size_t i = 0; i < k_records; ++i)
    {
        m_framer->write(maps_delta_record{ .timestamp_ns = i,
                                           .operation    = maps_delta_record::op::add,
                                           .module = numbered_module(i, k_path_length) });
    }
    m_framer->flush();

    ASSERT_EQ(m_units.size(), 3U);
    const std::array sizes = { k_per_unit, k_per_unit, k_in_last };
    for(std::size_t i = 0; i < m_units.size(); ++i)
    {
        std::uint64_t chunk_seq = 0;
        std::memcpy(&chunk_seq, m_units[i].data(), sizeof(chunk_seq));
        EXPECT_EQ(chunk_seq, i);
        // Whole records only.
        EXPECT_EQ(m_units[i].size(), sizeof(chunk_header) + (sizes[i] * k_record_bytes));
    }

    std::uint64_t next = 0;
    EXPECT_CALL(m_handler, on_maps_delta(_))
        .Times(static_cast<int>(k_records))
        .WillRepeatedly([&next](const maps_delta_record& record) {
            EXPECT_EQ(record.timestamp_ns, next++);
        });
    read_all();
}

TEST_P(malformed_unit_test_interface, throws_without_handing_over_the_bad_record)
{
    // The unit that the inputs are damaged from is accepted.
    StrictMock<mock_record_handler> accepting;
    EXPECT_CALL(accepting, on_maps_delta(_));
    reader{}.feed(unit_of(record_type::maps_delta, delta_body(0, module_entry("/a"))),
                  accepting);

    StrictMock<mock_record_handler> handler;
    const auto                      message = rejection_of(GetParam().unit, handler);
    EXPECT_TRUE(message.starts_with("call-stack stream: ")) << message;
    EXPECT_NE(message.find(GetParam().broken_rule), std::string::npos) << message;
}

INSTANTIATE_TEST_SUITE_P(module_stream, malformed_unit_test_interface,
                         ::testing::ValuesIn(malformed_inputs()),
                         [](const auto& info) { return std::string{ info.param.name }; });

TEST_F(module_stream_test_interface, records_before_a_malformed_one_are_handed_over)
{
    auto unit = unit_of(record_type::maps_delta, delta_body(0, module_entry("/a")));
    // Too few for the header of a second record.
    unit.insert(unit.end(), 2, std::byte{ 0 });

    EXPECT_CALL(m_handler, on_maps_delta(_));
    const auto message = rejection_of(unit, m_handler);

    EXPECT_NE(message.find("too few for a record header"), std::string::npos) << message;
}

TEST_F(module_stream_test_interface, module_list_is_split_only_above_the_record_limit)
{
    // 124 entries of 528 bytes and one of 51 fill a record body with its 12-byte prefix.
    constexpr std::size_t k_entries     = 124;
    constexpr std::size_t k_path_length = 500;
    constexpr std::size_t k_last_path   = 23;

    maps_init_record list{ .timestamp_ns = 1, .modules = {} };
    for(std::size_t i = 0; i < k_entries; ++i)
    {
        list.modules.push_back(numbered_module(i, k_path_length));
    }
    list.modules.push_back(numbered_module(k_entries, k_last_path));
    m_framer->write_split(list);
    list.modules.back() = numbered_module(k_entries, k_last_path + 1);
    m_framer->write_split(list);
    m_framer->flush();

    std::vector<std::size_t> modules_per_record;
    EXPECT_CALL(m_handler, on_maps_init(_))
        .WillRepeatedly([&modules_per_record](const maps_init_record& record) {
            modules_per_record.push_back(record.modules.size());
        });
    read_all();

    EXPECT_EQ(modules_per_record,
              (std::vector<std::size_t>{ k_entries + 1, k_entries, 1 }));
}

TEST_F(module_stream_test_interface, unit_is_closed_only_above_the_chunk_size)
{
    constexpr std::size_t k_fixed_bytes =
        k_record_header_bytes + k_delta_prefix_bytes + k_module_fixed_bytes;
    constexpr std::size_t k_path_length = 1000;
    constexpr std::size_t k_records =
        (k_chunk_bytes - sizeof(chunk_header)) / (k_fixed_bytes + k_path_length);
    // The path of one more record that fills the unit exactly.
    constexpr std::size_t k_last_path = k_chunk_bytes - sizeof(chunk_header) -
                                        (k_records * (k_fixed_bytes + k_path_length)) -
                                        k_fixed_bytes;

    const auto write = [this](std::size_t path_length) {
        m_framer->write(maps_delta_record{ .timestamp_ns = 1,
                                           .operation    = maps_delta_record::op::add,
                                           .module = numbered_module(1, path_length) });
    };
    for(const std::size_t last_path : { k_last_path, k_last_path + 1 })
    {
        for(std::size_t i = 0; i < k_records; ++i)
        {
            write(k_path_length);
        }
        write(last_path);
        m_framer->flush();
    }

    std::vector<std::size_t> sizes;
    sizes.reserve(m_units.size());
    for(const auto& unit : m_units)
    {
        sizes.push_back(unit.size());
    }
    constexpr std::size_t k_without_last =
        sizeof(chunk_header) + (k_records * (k_fixed_bytes + k_path_length));
    EXPECT_EQ(sizes, (std::vector<std::size_t>{ k_chunk_bytes, k_without_last,
                                                sizeof(chunk_header) + k_fixed_bytes +
                                                    k_last_path + 1 }));
}

TEST_F(module_stream_test_interface, exception_of_the_handler_passes)
{
    m_framer->write(maps_init_record{ .timestamp_ns = 1, .modules = {} });
    m_framer->flush();

    EXPECT_CALL(m_handler, on_maps_init(_)).WillOnce([](const maps_init_record&) {
        throw handler_error{};
    });
    EXPECT_THROW(read_all(), handler_error);
}

TEST(module_stream_sink_test, exception_of_the_sink_passes)
{
    // Nothing reaches the sink before the chunk is full or flushed.
    const auto framer = framer_with_failing_sink();
    framer->write(maps_init_record{ .timestamp_ns = 1, .modules = {} });
    EXPECT_TRUE(throws_sink_error([&] { framer->flush(); }));

    // From write() too, when a record does not fit into the chunk any more.
    const auto full = framer_with_failing_sink();
    EXPECT_TRUE(throws_sink_error([&] { write_more_than_a_chunk(*full); }));
}
}  // namespace rocprofsys::services::callstack
