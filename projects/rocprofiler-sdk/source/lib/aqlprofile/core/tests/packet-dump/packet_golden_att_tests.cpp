// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "packet_golden_att_json.hpp"
#include "packet_golden_fixture.hpp"
#include "packet_golden_options.hpp"
#include "packet_golden_utils.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
namespace fs = std::filesystem;
using namespace aqlprofile::packet_dump;

class aqlprofile_att_packet_golden_test : public aqlprofile_packet_golden_test
{};

// An empty parameter list selects aqlprofile's defaults.
const std::vector<aqlprofile_att_parameter_t> att_default_parameters{};

// relocated_allocation_bases() keeps address bits 44 and up at the dump base's 0b010; these flip
// bit 44 and bits 45-46. The sanitizer allocators occupy 0x5000... and 0x6000....
constexpr uintptr_t relocation_base_bit_44     = 0x300000000000;
constexpr uintptr_t relocation_base_bits_45_46 = 0x400000000000;

// Absolute register numbers of the trace-buffer base registers, each pair holding address bits
// 12-43 and 44 and up: gfx9 SQ_THREAD_TRACE_BASE/BASE2 (UCONFIG); gfx12
// SQ_THREAD_TRACE_BUF0/BUF1_BASE_LO/HI at the fixture's GC base 0xA000.
struct base_register_pair
{
    uint32_t lo = 0;
    uint32_t hi = 0;
};

std::vector<base_register_pair>
trace_base_registers(const std::string& gfx)
{
    if(gfx == "gfx942") return {{0xC330, 0xC337}};
    if(gfx == "gfx1201") return {{0xD9E7, 0xD9E8}, {0xD9EA, 0xD9EB}};
    throw std::runtime_error{"no trace-buffer base registers known for " + gfx};
}

// One address in a PM4 stream: address = (lo << lo_shift) | (hi << hi_shift).
struct address_field
{
    size_t   lo_dword = 0;
    size_t   hi_dword = 0;
    unsigned lo_shift = 0;
    unsigned hi_shift = 0;
};

std::vector<address_field>
decode_address_fields(const std::vector<uint8_t>&            stream,
                      const std::vector<base_register_pair>& base_registers)
{
    constexpr uint32_t packet_3_copy_data       = 0x40;
    constexpr uint32_t packet_3_acquire_mem     = 0x58;
    constexpr uint32_t packet_3_set_uconfig_reg = 0x79;
    constexpr uint32_t uconfig_space_start      = 0xC000;
    constexpr uint32_t copy_sel_register        = 0;
    constexpr uint32_t copy_sel_tc_l2           = 2;
    constexpr uint32_t copy_src_sel_gfx9_memory = 1;
    constexpr uint32_t copy_src_sel_immediate   = 5;
    constexpr uint32_t copy_dst_sel_gfx9_memory = 5;

    const auto dword = [&stream](size_t index) {
        return load_le_dword(stream.data() + index * sizeof(uint32_t));
    };

    std::vector<address_field>         fields{};
    std::vector<std::optional<size_t>> pending_lo(base_registers.size());

    const auto register_write = [&](uint32_t reg, size_t value_dword) {
        for(size_t pair = 0; pair < base_registers.size(); ++pair)
        {
            if(reg == base_registers.at(pair).lo)
            {
                if(pending_lo.at(pair))
                    throw std::runtime_error{"trace-buffer base low half written twice"};
                pending_lo.at(pair) = value_dword;
            }
            else if(reg == base_registers.at(pair).hi)
            {
                if(!pending_lo.at(pair))
                    throw std::runtime_error{"trace-buffer base high half without its low half"};
                // STOP clears the base registers with zeros, which hold no address.
                if(dword(*pending_lo.at(pair)) != 0 || dword(value_dword) != 0)
                    fields.push_back({*pending_lo.at(pair), value_dword, 12, 44});
                pending_lo.at(pair).reset();
            }
        }
    };

    for(const auto& packet : split_pm4_stream(stream))
    {
        const size_t body        = packet.byte_offset / sizeof(uint32_t) + 1;
        const size_t body_dwords = packet.byte_size / sizeof(uint32_t) - 1;
        if(packet.opcode == packet_3_copy_data)
        {
            if(body_dwords < 5) throw std::runtime_error{"short COPY_DATA packet"};
            const uint32_t src_sel = dword(body) & 0xF;
            const uint32_t dst_sel = (dword(body) >> 8) & 0xF;
            if(src_sel == copy_sel_tc_l2 || src_sel == copy_src_sel_gfx9_memory)
                fields.push_back({body + 1, body + 2, 0, 32});
            if(dst_sel == copy_sel_tc_l2 || dst_sel == copy_dst_sel_gfx9_memory)
                fields.push_back({body + 3, body + 4, 0, 32});
            if(src_sel == copy_src_sel_immediate && dst_sel == copy_sel_register)
                register_write(dword(body + 3), body + 1);
        }
        else if(packet.opcode == packet_3_acquire_mem)
        {
            if(body_dwords < 5) throw std::runtime_error{"short ACQUIRE_MEM packet"};
            fields.push_back({body + 3, body + 4, 8, 40});
        }
        else if(packet.opcode == packet_3_set_uconfig_reg)
        {
            for(size_t value = 1; value < body_dwords; ++value)
                register_write(
                    uconfig_space_start + (dword(body) & 0xFFFF) + static_cast<uint32_t>(value - 1),
                    body + value);
        }
    }
    for(const auto& lo : pending_lo)
        if(lo) throw std::runtime_error{"trace-buffer base low half without its high half"};
    return fields;
}

struct allocation_offset
{
    size_t   allocation = 0;
    uint64_t offset     = 0;
};

// One past the end of an allocation counts as inside it.
std::optional<allocation_offset>
locate_address(uint64_t address, const std::vector<packet_allocation>& allocations)
{
    for(size_t index = 0; index < allocations.size(); ++index)
    {
        const auto& allocation = allocations.at(index);
        if(address >= allocation.base && address - allocation.base <= allocation.size_bytes)
            return allocation_offset{index, address - allocation.base};
    }
    return std::nullopt;
}

// Every decoded address must point at the same offset of the same allocation in both runs, and
// every other dword must be unchanged. Returns the number of address fields.
size_t
expect_addresses_follow_allocations(const std::vector<uint8_t>&            baseline_stream,
                                    const std::vector<uint8_t>&            moved_stream,
                                    const std::vector<packet_allocation>&  baseline,
                                    const std::vector<packet_allocation>&  moved,
                                    const std::vector<base_register_pair>& base_registers)
{
    EXPECT_EQ(moved_stream.size(), baseline_stream.size());
    if(moved_stream.size() != baseline_stream.size()) return 0;

    const auto baseline_packets = split_pm4_stream(baseline_stream);
    const auto moved_packets    = split_pm4_stream(moved_stream);
    EXPECT_EQ(moved_packets.size(), baseline_packets.size());
    for(size_t index = 0; index < baseline_packets.size() && index < moved_packets.size(); ++index)
    {
        EXPECT_EQ(moved_packets.at(index).byte_offset, baseline_packets.at(index).byte_offset);
        EXPECT_EQ(moved_packets.at(index).byte_size, baseline_packets.at(index).byte_size);
        EXPECT_EQ(moved_packets.at(index).opcode, baseline_packets.at(index).opcode);
    }

    const auto address = [](const std::vector<uint8_t>& stream, const address_field& field) {
        const auto* bytes = stream.data();
        return (uint64_t{load_le_dword(bytes + field.lo_dword * sizeof(uint32_t))}
                << field.lo_shift) |
               (uint64_t{load_le_dword(bytes + field.hi_dword * sizeof(uint32_t))}
                << field.hi_shift);
    };

    const auto        fields = decode_address_fields(baseline_stream, base_registers);
    std::vector<bool> is_address(baseline_stream.size() / sizeof(uint32_t), false);
    for(const auto& field : fields)
    {
        is_address.at(field.lo_dword) = true;
        is_address.at(field.hi_dword) = true;

        const auto lhs = locate_address(address(baseline_stream, field), baseline);
        const auto rhs = locate_address(address(moved_stream, field), moved);
        EXPECT_TRUE(lhs && rhs) << "address at dword " << field.lo_dword
                                << " is outside every allocation";
        if(!lhs || !rhs) continue;
        EXPECT_EQ(rhs->allocation, lhs->allocation) << "address at dword " << field.lo_dword;
        EXPECT_EQ(rhs->offset, lhs->offset) << "address at dword " << field.lo_dword;
    }

    for(size_t index = 0; index < is_address.size(); ++index)
    {
        if(is_address.at(index)) continue;
        EXPECT_EQ(load_le_dword(moved_stream.data() + index * sizeof(uint32_t)),
                  load_le_dword(baseline_stream.data() + index * sizeof(uint32_t)))
            << "non-address dword " << index << " changed";
    }
    return fields.size();
}

TEST_F(aqlprofile_att_packet_golden_test, dump_att_packets)
{
    for(const auto& architecture : get_packet_test_options().att)
    {
        SCOPED_TRACE(architecture.gfx);
        select_fixture(architecture.gfx);
        const aqlprofile_agent_handle_t agent = register_packet_agent(architecture.gfx);

        const fs::path output_directory = packet_dump_path_ / architecture.gfx / "att";
        ASSERT_TRUE(fs::create_directories(output_directory) || fs::is_directory(output_directory));

        auto document = make_att_json_document(architecture.gfx);
        append_att_json(
            document,
            att_default_parameters,
            generate_att_packet_streams(agent, att_default_parameters, deterministic_address_base));
        write_att_json(output_directory / "create.json", document);
    }
}

TEST_F(aqlprofile_att_packet_golden_test, repeated_creates_are_identical)
{
    for(const auto& architecture : get_packet_test_options().att)
    {
        SCOPED_TRACE(architecture.gfx);
        select_fixture(architecture.gfx);
        const aqlprofile_agent_handle_t agent = register_packet_agent(architecture.gfx);

        const auto first =
            generate_att_packet_streams(agent, att_default_parameters, deterministic_address_base);
        const auto second =
            generate_att_packet_streams(agent, att_default_parameters, deterministic_address_base);
        EXPECT_EQ(second.start, first.start);
        EXPECT_EQ(second.stop, first.stop);
        EXPECT_EQ(std::memcmp(&second.aql, &first.aql, sizeof(first.aql)), 0);
        EXPECT_EQ(second.allocations, first.allocations);
        EXPECT_EQ(second.memory_copies, first.memory_copies);
    }
}

TEST_F(aqlprofile_att_packet_golden_test, allocation_bases_only_change_address_fields)
{
    auto allocation_bases = relocated_allocation_bases(relocation_seed(), 16);
    allocation_bases.push_back(relocation_base_bit_44);
    allocation_bases.push_back(relocation_base_bits_45_46);

    for(const auto& architecture : get_packet_test_options().att)
    {
        SCOPED_TRACE(architecture.gfx);
        select_fixture(architecture.gfx);
        const aqlprofile_agent_handle_t agent          = register_packet_agent(architecture.gfx);
        const auto                      base_registers = trace_base_registers(architecture.gfx);

        const auto baseline =
            generate_att_packet_streams(agent, att_default_parameters, deterministic_address_base);
        for(const uintptr_t allocation_base : allocation_bases)
        {
            SCOPED_TRACE("allocation_base=" + std::to_string(allocation_base));
            const auto moved =
                generate_att_packet_streams(agent, att_default_parameters, allocation_base);

            ASSERT_EQ(moved.allocations.size(), baseline.allocations.size());
            for(size_t index = 0; index < baseline.allocations.size(); ++index)
            {
                auto expected = baseline.allocations.at(index);
                expected.base = moved.allocations.at(index).base;
                EXPECT_EQ(moved.allocations.at(index), expected);
            }
            EXPECT_EQ(moved.memory_copies, baseline.memory_copies);
            expect_only_ib_target_moved(baseline.aql.start_packet,
                                        baseline.command_base,
                                        moved.aql.start_packet,
                                        moved.command_base);
            expect_only_ib_target_moved(baseline.aql.stop_packet,
                                        baseline.command_base,
                                        moved.aql.stop_packet,
                                        moved.command_base);
            EXPECT_GT(expect_addresses_follow_allocations(baseline.start,
                                                          moved.start,
                                                          baseline.allocations,
                                                          moved.allocations,
                                                          base_registers),
                      0u);
            EXPECT_GT(expect_addresses_follow_allocations(baseline.stop,
                                                          moved.stop,
                                                          baseline.allocations,
                                                          moved.allocations,
                                                          base_registers),
                      0u);
        }
    }
}

}  // namespace
