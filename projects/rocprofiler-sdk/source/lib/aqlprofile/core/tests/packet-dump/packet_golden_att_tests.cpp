// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "packet_golden_att_json.hpp"
#include "packet_golden_fixture.hpp"
#include "packet_golden_json.hpp"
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
{
protected:
    void SetUp() override
    {
        aqlprofile_packet_golden_test::SetUp();
        if(get_packet_test_options().att.empty()) GTEST_SKIP() << "no ATT architectures requested";
    }
};

struct att_case
{
    std::string                             name{};
    std::vector<aqlprofile_att_parameter_t> parameters{};
    bool                                    buffer_packets = false;
    // Made after one call per shader engine with room for 64 packets.
    std::vector<att_buffer_packet_call> extra_buffer_packet_calls{};
};

// get_buffer_packets only succeeds with NUM_BUFFERS > 1, so only these cases call it.
att_case
multi_buffer_case(std::string                             name,
                  std::vector<aqlprofile_att_parameter_t> parameters,
                  std::vector<att_buffer_packet_call>     extra_buffer_packet_calls = {})
{
    return {std::move(name), std::move(parameters), true, std::move(extra_buffer_packet_calls)};
}

std::vector<att_buffer_packet_call>
buffer_packet_calls(const std::string& gfx, const att_case& test_case)
{
    constexpr uint64_t capacity = 64;

    std::vector<att_buffer_packet_call> calls{};
    if(!test_case.buffer_packets) return calls;
    for(uint32_t shader_engine = 0; shader_engine < packet_agent_info(gfx).se_num; ++shader_engine)
        calls.push_back({shader_engine, capacity});
    calls.insert(calls.end(),
                 test_case.extra_buffer_packet_calls.begin(),
                 test_case.extra_buffer_packet_calls.end());
    return calls;
}

aqlprofile_att_parameter_t
att_parameter(uint32_t name, uint32_t value)
{
    aqlprofile_att_parameter_t parameter{};
    parameter.parameter_name = static_cast<hsa_ven_amd_aqlprofile_parameter_name_t>(name);
    parameter.value          = value;
    return parameter;
}

aqlprofile_att_parameter_t
att_perfcounter(uint32_t counter_id, uint32_t simd_mask)
{
    aqlprofile_att_parameter_t parameter{};
    parameter.parameter_name = HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_PERFCOUNTER_NAME;
    parameter.counter_id     = counter_id;
    parameter.simd_mask      = simd_mask;
    return parameter;
}

// SDK presets keep rocprofiler-sdk's parameter order: CU target, SE mask, SIMD and buffer size
// first, then the optional ones.
std::vector<att_case>
att_cases(const std::string& gfx)
{
    constexpr uint32_t mib = 1u << 20;

    const auto sdk_parameters = [](uint32_t buffer_size) {
        return std::vector<aqlprofile_att_parameter_t>{
            att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_COMPUTE_UNIT_TARGET, 1),
            att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SE_MASK, 0x1),
            att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SIMD_SELECTION, 0xF),
            att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_ATT_BUFFER_SIZE, buffer_size),
        };
    };

    std::vector<att_case> cases = {
        {"defaults", {}},
        {"target_cu_1",
         {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_COMPUTE_UNIT_TARGET, 1)}},
        {"target_cu_15",
         {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_COMPUTE_UNIT_TARGET, 15)}},
        {"se_mask_0x3", {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SE_MASK, 0x3)}},
        {"se_mask_0x11", {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SE_MASK, 0x11)}},
        {"se_mask_all", {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SE_MASK, ~0u)}},
        {"simd_select_0x1",
         {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SIMD_SELECTION, 0x1)}},
        {"occupancy_mode",
         {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_OCCUPANCY_MODE, 1)}},
        {"buffer_size_64mib",
         {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_ATT_BUFFER_SIZE, 64 * mib)}},
        // rocprofiler-sdk sends the low half, then the high half only when it is non-zero.
        {"buffer_size_4gib",
         {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_ATT_BUFFER_SIZE, 0),
          att_parameter(AQLPROFILE_ATT_PARAMETER_NAME_BUFFER_SIZE_HIGH, 1)}},
        {"rt_timestamp_disabled",
         {att_parameter(AQLPROFILE_ATT_PARAMETER_NAME_RT_TIMESTAMP,
                        AQLPROFILE_ATT_PARAMETER_RT_TIMESTAMP_DISABLE)}},
        // The extra call's packet array is too small for the two-buffer ring.
        multi_buffer_case("num_buffers_2",
                          {att_parameter(AQLPROFILE_ATT_PARAMETER_NAME_NUM_BUFFERS, 2)},
                          {{0, 1}}),
        multi_buffer_case("num_buffers_3",
                          {att_parameter(AQLPROFILE_ATT_PARAMETER_NAME_NUM_BUFFERS, 3)}),
        multi_buffer_case("se_mask_all_num_buffers_2",
                          {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SE_MASK, ~0u),
                           att_parameter(AQLPROFILE_ATT_PARAMETER_NAME_NUM_BUFFERS, 2)}),
        multi_buffer_case("se_mask_0x13_num_buffers_2",
                          {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SE_MASK, 0x13),
                           att_parameter(AQLPROFILE_ATT_PARAMETER_NAME_NUM_BUFFERS, 2)}),
        {"sdk_defaults", sdk_parameters(128 * mib)},
        {"rocprofv3_defaults", sdk_parameters(384 * mib)},
    };

    // rocprofiler-sdk passes room for 6 packets, which NUM_BUFFERS 3 fills exactly on gfx12
    // because it doubles odd rings.
    const uint64_t exact_fit    = gfx == "gfx1201" ? 6 : 3;
    auto           no_intercept = sdk_parameters(384 * mib);
    no_intercept.push_back(att_parameter(AQLPROFILE_ATT_PARAMETER_NAME_NUM_BUFFERS, 3));
    cases.push_back(
        multi_buffer_case("rocprofv3_no_intercept", std::move(no_intercept), {{0, exact_fit}}));

    // rocprofiler-sdk rejects exec-mask tracing before gfx12, and rocprofv3 offers activity
    // counters on gfx9 only.
    if(gfx == "gfx1201")
    {
        cases.push_back(
            {"exec_mask_trace", {att_parameter(AQLPROFILE_ATT_PARAMETER_NAME_EXEC_MASK_TRACE, 1)}});
    }
    else if(gfx == "gfx942")
    {
        // rocprofv3 --att-activity 8: its eight SQ counters (gfx942 events from config.yaml),
        // then PERFCOUNTER_CTRL = 8 - 1. rocprofiler-sdk sends a counter exclude mask as its
        // complement, right after the buffer size.
        const auto activity = [&sdk_parameters](std::optional<uint32_t> perfcounter_mask) {
            auto parameters = sdk_parameters(384 * mib);
            if(perfcounter_mask)
                parameters.push_back(att_parameter(
                    HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_PERFCOUNTER_MASK, *perfcounter_mask));
            for(const uint32_t event : {13u, 77u, 104u, 103u, 102u, 108u, 105u, 107u})
                parameters.push_back(att_perfcounter(event, 0xF));
            parameters.push_back(
                att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_PERFCOUNTER_CTRL, 7));
            return parameters;
        };
        cases.push_back({"rocprofv3_att_activity", activity(std::nullopt)});
        cases.push_back({"rocprofv3_att_activity_perfcounter_mask", activity(~0x1u)});
    }
    return cases;
}

struct att_failure_case
{
    std::string                             name{};
    std::vector<aqlprofile_att_parameter_t> parameters{};
    std::optional<att_injected_failure>     injected_failure{};
};

// Injected failures cover every allocation of a create without extra trace buffers (defaults)
// and with two (NUM_BUFFERS 3), and both copies; other parameters only change sizes.
std::vector<att_failure_case>
att_failure_cases(const std::string& gfx)
{
    constexpr uint32_t unknown_parameter_name = AQLPROFILE_ATT_PARAMETER_NAME_EXEC_MASK_TRACE + 1;

    std::vector<att_failure_case> cases = {
        {"unknown_parameter_name", {att_parameter(unknown_parameter_name, 0)}},
        {"vm_id_mask", {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_VM_ID_MASK, 0)}},
        {"mask", {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_MASK, 0)}},
        {"token_mask", {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_TOKEN_MASK, 0)}},
        {"token_mask2", {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_TOKEN_MASK2, 0)}},
        {"sample_rate", {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SAMPLE_RATE, 0)}},
        {"k_concurrent", {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_K_CONCURRENT, 0)}},
        {"num_buffers_0", {att_parameter(AQLPROFILE_ATT_PARAMETER_NAME_NUM_BUFFERS, 0)}},
        {"target_cu_16",
         {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_COMPUTE_UNIT_TARGET, 16)}},
        {"se_mask_0", {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SE_MASK, 0)}},
        {"buffer_size_below_128kib",
         {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_ATT_BUFFER_SIZE, (1u << 17) - 1)}},
    };

    std::vector<aqlprofile_att_parameter_t> counters{};
    for(const uint32_t event : {13u, 77u, 104u, 103u, 102u, 108u, 105u, 107u, 14u})
        counters.push_back(att_perfcounter(event, 0xF));
    cases.push_back({"ninth_perfcounter", std::move(counters)});

    // SE_MASK is ANDed with the agent's shader engines: gfx1201 has four, so 0x10 becomes 0.
    // gfx942 splits 1 MiB over 32 shader engines, below the 128 KiB minimum per engine.
    if(gfx == "gfx1201")
        cases.push_back(
            {"se_mask_0x10", {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SE_MASK, 0x10)}});
    else if(gfx == "gfx942")
        cases.push_back(
            {"se_mask_all_buffer_size_1mib",
             {att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SE_MASK, ~0u),
              att_parameter(HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_ATT_BUFFER_SIZE, 1u << 20)}});

    const auto inject = [](packet_callback callback, size_t call_index) {
        return att_injected_failure{callback, call_index, HSA_STATUS_ERROR_OUT_OF_RESOURCES};
    };
    for(size_t call = 0; call < 3; ++call)
        cases.push_back({"defaults_allocation_" + std::to_string(call) + "_fails",
                         {},
                         inject(packet_callback::allocate, call)});
    for(size_t call = 0; call < 2; ++call)
        cases.push_back({"defaults_copy_" + std::to_string(call) + "_fails",
                         {},
                         inject(packet_callback::copy, call)});
    for(size_t call = 0; call < 5; ++call)
        cases.push_back({"num_buffers_3_allocation_" + std::to_string(call) + "_fails",
                         {att_parameter(AQLPROFILE_ATT_PARAMETER_NAME_NUM_BUFFERS, 3)},
                         inject(packet_callback::allocate, call)});
    return cases;
}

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

struct codeobj_marker_case
{
    std::string name{};
    uint64_t    id         = 0;
    uint64_t    addr       = 0;
    uint64_t    size       = 0;
    bool        is_unload  = false;
    bool        from_start = false;
};

// IDs below 2^30 travel in the tail's 30-bit legacy_id; larger IDs add ID_LO/ID_HI records.
std::vector<codeobj_marker_case>
codeobj_marker_cases()
{
    constexpr uint64_t addr     = 0x00007f1234567000;
    constexpr uint64_t size     = 0x2a000;
    constexpr uint64_t large_id = 0x123456789abc;
    return {
        {"load", 1, addr, size, false, false},
        {"load_from_start", 1, addr, size, false, true},
        {"unload", 1, addr, size, true, false},
        {"unload_from_start", 1, addr, size, true, true},
        {"load_id_zero", 0, addr, size, false, false},
        {"load_max_legacy_id", (uint64_t{1} << 30) - 1, addr, size, false, false},
        {"load_min_large_id", uint64_t{1} << 30, addr, size, false, false},
        {"load_large_fields", large_id, 0xfedcba9876543000, 0x123456789, false, false},
        {"unload_large_id", large_id, addr, size, true, false},
    };
}

aqlprofile_att_codeobj_data_t
codeobj_marker_data(aqlprofile_agent_handle_t agent, const codeobj_marker_case& marker)
{
    aqlprofile_att_codeobj_data_t data{};
    data.id        = marker.id;
    data.addr      = marker.addr;
    data.size      = marker.size;
    data.agent     = agent;
    data.isUnload  = marker.is_unload ? 1 : 0;
    data.fromStart = marker.from_start ? 1 : 0;
    return data;
}

void
expect_same_buffer_packet(const att_buffer_packet& lhs, const att_buffer_packet& rhs)
{
    EXPECT_EQ(rhs.allocation_index, lhs.allocation_index);
    EXPECT_EQ(std::memcmp(&rhs.aql, &lhs.aql, sizeof(lhs.aql)), 0);
    EXPECT_EQ(rhs.stream, lhs.stream);
}

void
expect_same_buffer_packets(const std::vector<att_buffer_packets>& lhs,
                           const std::vector<att_buffer_packets>& rhs)
{
    ASSERT_EQ(rhs.size(), lhs.size());
    for(size_t index = 0; index < lhs.size(); ++index)
    {
        const auto& expected = lhs.at(index);
        const auto& actual   = rhs.at(index);
        SCOPED_TRACE("shader_engine=" + std::to_string(expected.shader_engine));
        EXPECT_EQ(actual.shader_engine, expected.shader_engine);
        EXPECT_EQ(actual.capacity, expected.capacity);
        EXPECT_EQ(actual.status, expected.status);
        EXPECT_EQ(actual.num_buffer_packets_written, expected.num_buffer_packets_written);
        EXPECT_EQ(actual.header_written, expected.header_written);
        EXPECT_EQ(actual.header, expected.header);
        EXPECT_EQ(actual.allocations, expected.allocations);
        expect_same_buffer_packet(expected.status_packet, actual.status_packet);
        ASSERT_EQ(actual.swap_packets.size(), expected.swap_packets.size());
        for(size_t packet = 0; packet < expected.swap_packets.size(); ++packet)
            expect_same_buffer_packet(expected.swap_packets.at(packet),
                                      actual.swap_packets.at(packet));
    }
}

void
expect_buffer_packets_follow_allocations(const att_packet_streams&              baseline,
                                         const att_packet_streams&              moved,
                                         const std::vector<base_register_pair>& base_registers)
{
    ASSERT_EQ(moved.buffer_packets.size(), baseline.buffer_packets.size());
    for(size_t index = 0; index < baseline.buffer_packets.size(); ++index)
    {
        const auto& lhs = baseline.buffer_packets.at(index);
        const auto& rhs = moved.buffer_packets.at(index);
        SCOPED_TRACE("shader_engine=" + std::to_string(lhs.shader_engine));
        EXPECT_EQ(rhs.capacity, lhs.capacity);
        ASSERT_EQ(rhs.status, lhs.status);
        EXPECT_EQ(rhs.num_buffer_packets_written, lhs.num_buffer_packets_written);
        EXPECT_EQ(rhs.header_written, lhs.header_written);
        if(lhs.status != HSA_STATUS_SUCCESS) continue;
        EXPECT_EQ(rhs.header, lhs.header);
        ASSERT_EQ(rhs.allocations.size(), lhs.allocations.size());
        for(size_t allocation = 0; allocation < lhs.allocations.size(); ++allocation)
        {
            auto expected = lhs.allocations.at(allocation);
            expected.base = rhs.allocations.at(allocation).base;
            EXPECT_EQ(rhs.allocations.at(allocation), expected);
        }

        const auto follow = [&](const att_buffer_packet& before, const att_buffer_packet& after) {
            EXPECT_EQ(after.allocation_index, before.allocation_index);
            expect_only_ib_target_moved(before.aql,
                                        lhs.allocations.at(before.allocation_index).base,
                                        after.aql,
                                        rhs.allocations.at(after.allocation_index).base);
            EXPECT_GT(expect_addresses_follow_allocations(before.stream,
                                                          after.stream,
                                                          baseline.allocations,
                                                          moved.allocations,
                                                          base_registers),
                      0u);
        };
        follow(lhs.status_packet, rhs.status_packet);
        ASSERT_EQ(rhs.swap_packets.size(), lhs.swap_packets.size());
        for(size_t packet = 0; packet < lhs.swap_packets.size(); ++packet)
            follow(lhs.swap_packets.at(packet), rhs.swap_packets.at(packet));
    }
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
        write_topology_document(packet_dump_path_, architecture.gfx);

        auto document = make_att_json_document(architecture.gfx);
        for(const auto& test_case : att_cases(architecture.gfx))
        {
            SCOPED_TRACE(test_case.name);
            append_att_json(
                document,
                test_case.name,
                test_case.parameters,
                generate_att_packet_streams(agent,
                                            test_case.parameters,
                                            deterministic_address_base,
                                            buffer_packet_calls(architecture.gfx, test_case)));
        }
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

        for(const auto& test_case : att_cases(architecture.gfx))
        {
            SCOPED_TRACE(test_case.name);
            const auto calls = buffer_packet_calls(architecture.gfx, test_case);
            const auto first = generate_att_packet_streams(
                agent, test_case.parameters, deterministic_address_base, calls);
            const auto second = generate_att_packet_streams(
                agent, test_case.parameters, deterministic_address_base, calls);
            EXPECT_EQ(second.start, first.start);
            EXPECT_EQ(second.stop, first.stop);
            EXPECT_EQ(std::memcmp(&second.aql, &first.aql, sizeof(first.aql)), 0);
            EXPECT_EQ(second.allocations, first.allocations);
            EXPECT_EQ(second.memory_copies, first.memory_copies);
            expect_same_buffer_packets(first.buffer_packets, second.buffer_packets);
        }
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

        for(const auto& test_case : att_cases(architecture.gfx))
        {
            SCOPED_TRACE(test_case.name);
            const auto calls    = buffer_packet_calls(architecture.gfx, test_case);
            const auto baseline = generate_att_packet_streams(
                agent, test_case.parameters, deterministic_address_base, calls);
            for(const uintptr_t allocation_base : allocation_bases)
            {
                SCOPED_TRACE("allocation_base=" + std::to_string(allocation_base));
                const auto moved = generate_att_packet_streams(
                    agent, test_case.parameters, allocation_base, calls);
                expect_buffer_packets_follow_allocations(baseline, moved, base_registers);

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
}

TEST_F(aqlprofile_att_packet_golden_test, dump_att_codeobj_markers)
{
    for(const auto& architecture : get_packet_test_options().att)
    {
        SCOPED_TRACE(architecture.gfx);
        select_fixture(architecture.gfx);
        const aqlprofile_agent_handle_t agent = register_packet_agent(architecture.gfx);

        const fs::path output_directory = packet_dump_path_ / architecture.gfx / "att";
        ASSERT_TRUE(fs::create_directories(output_directory) || fs::is_directory(output_directory));
        write_topology_document(packet_dump_path_, architecture.gfx);

        auto document = make_att_codeobj_marker_json_document(architecture.gfx);
        for(const auto& marker : codeobj_marker_cases())
        {
            SCOPED_TRACE(marker.name);
            const auto data = codeobj_marker_data(agent, marker);
            append_att_codeobj_marker_json(
                document,
                marker.name,
                data,
                generate_att_codeobj_marker(data, deterministic_address_base));
        }
        write_att_json(output_directory / "codeobj_marker.json", document);
    }
}

TEST_F(aqlprofile_att_packet_golden_test, repeated_codeobj_markers_are_identical)
{
    for(const auto& architecture : get_packet_test_options().att)
    {
        SCOPED_TRACE(architecture.gfx);
        select_fixture(architecture.gfx);
        const aqlprofile_agent_handle_t agent = register_packet_agent(architecture.gfx);

        for(const auto& marker : codeobj_marker_cases())
        {
            SCOPED_TRACE(marker.name);
            const auto data   = codeobj_marker_data(agent, marker);
            const auto first  = generate_att_codeobj_marker(data, deterministic_address_base);
            const auto second = generate_att_codeobj_marker(data, deterministic_address_base);
            EXPECT_EQ(second.allocations, first.allocations);
            expect_same_buffer_packet(first.packet, second.packet);
        }
    }
}

TEST_F(aqlprofile_att_packet_golden_test, codeobj_marker_allocation_bases_only_move_the_ib)
{
    auto allocation_bases = relocated_allocation_bases(relocation_seed(), 16);
    allocation_bases.push_back(relocation_base_bit_44);
    allocation_bases.push_back(relocation_base_bits_45_46);

    for(const auto& architecture : get_packet_test_options().att)
    {
        SCOPED_TRACE(architecture.gfx);
        select_fixture(architecture.gfx);
        const aqlprofile_agent_handle_t agent = register_packet_agent(architecture.gfx);

        for(const auto& marker : codeobj_marker_cases())
        {
            SCOPED_TRACE(marker.name);
            const auto data     = codeobj_marker_data(agent, marker);
            const auto baseline = generate_att_codeobj_marker(data, deterministic_address_base);
            for(const uintptr_t allocation_base : allocation_bases)
            {
                SCOPED_TRACE("allocation_base=" + std::to_string(allocation_base));
                const auto moved = generate_att_codeobj_marker(data, allocation_base);
                ASSERT_EQ(moved.allocations.size(), 1u);
                auto expected = baseline.allocations.front();
                expected.base = moved.allocations.front().base;
                EXPECT_EQ(moved.allocations.front(), expected);
                expect_only_ib_target_moved(baseline.packet.aql,
                                            baseline.allocations.front().base,
                                            moved.packet.aql,
                                            moved.allocations.front().base);
                EXPECT_EQ(moved.packet.stream, baseline.packet.stream);
            }
        }
    }
}

// Copied bytes can hold allocation addresses, so compare them only between runs at one base.
void
expect_same_create_failure(const att_create_failure& lhs,
                           const att_create_failure& rhs,
                           bool                      compare_copied_bytes)
{
    EXPECT_EQ(rhs.status, lhs.status);
    EXPECT_EQ(rhs.handle_written, lhs.handle_written);
    EXPECT_EQ(rhs.start_packet_written, lhs.start_packet_written);
    EXPECT_EQ(rhs.stop_packet_written, lhs.stop_packet_written);
    ASSERT_EQ(rhs.callbacks.size(), lhs.callbacks.size());
    for(size_t index = 0; index < lhs.callbacks.size(); ++index)
    {
        const auto& expected = lhs.callbacks.at(index);
        const auto& actual   = rhs.callbacks.at(index);
        SCOPED_TRACE("callback=" + std::to_string(index));
        EXPECT_EQ(actual.call, expected.call);
        EXPECT_EQ(actual.allocation, expected.allocation);
        EXPECT_EQ(actual.offset_bytes, expected.offset_bytes);
        EXPECT_EQ(actual.size_bytes, expected.size_bytes);
        EXPECT_EQ(actual.flags.raw, expected.flags.raw);
        EXPECT_EQ(actual.status, expected.status);
        if(compare_copied_bytes)
        {
            EXPECT_EQ(actual.bytes, expected.bytes);
        }
    }
}

TEST_F(aqlprofile_att_packet_golden_test, dump_att_create_failures)
{
    for(const auto& architecture : get_packet_test_options().att)
    {
        SCOPED_TRACE(architecture.gfx);
        select_fixture(architecture.gfx);
        const aqlprofile_agent_handle_t agent = register_packet_agent(architecture.gfx);

        const fs::path output_directory = packet_dump_path_ / architecture.gfx / "att";
        ASSERT_TRUE(fs::create_directories(output_directory) || fs::is_directory(output_directory));
        write_topology_document(packet_dump_path_, architecture.gfx);

        auto document = make_att_create_failure_json_document(architecture.gfx);
        for(const auto& failure_case : att_failure_cases(architecture.gfx))
        {
            SCOPED_TRACE(failure_case.name);
            append_att_create_failure_json(
                document,
                failure_case.name,
                failure_case.parameters,
                failure_case.injected_failure,
                generate_att_create_failure(agent,
                                            failure_case.parameters,
                                            deterministic_address_base,
                                            failure_case.injected_failure));
        }
        write_att_json(output_directory / "create_failures.json", document);
    }
}

TEST_F(aqlprofile_att_packet_golden_test, repeated_create_failures_are_identical)
{
    for(const auto& architecture : get_packet_test_options().att)
    {
        SCOPED_TRACE(architecture.gfx);
        select_fixture(architecture.gfx);
        const aqlprofile_agent_handle_t agent = register_packet_agent(architecture.gfx);

        for(const auto& failure_case : att_failure_cases(architecture.gfx))
        {
            SCOPED_TRACE(failure_case.name);
            const auto generate = [&](uintptr_t allocation_base) {
                return generate_att_create_failure(
                    agent, failure_case.parameters, allocation_base, failure_case.injected_failure);
            };
            const auto first = generate(deterministic_address_base);
            expect_same_create_failure(first, generate(deterministic_address_base), true);
            expect_same_create_failure(first, generate(relocation_base_bit_44), false);
        }
    }
}

TEST_F(aqlprofile_att_packet_golden_test, failed_create_copies_match_successful_create)
{
    for(const auto& architecture : get_packet_test_options().att)
    {
        SCOPED_TRACE(architecture.gfx);
        select_fixture(architecture.gfx);
        const aqlprofile_agent_handle_t agent = register_packet_agent(architecture.gfx);

        size_t compared = 0;
        for(const auto& failure_case : att_failure_cases(architecture.gfx))
        {
            SCOPED_TRACE(failure_case.name);
            const auto                             failure = generate_att_create_failure(agent,
                                                             failure_case.parameters,
                                                             deterministic_address_base,
                                                             failure_case.injected_failure);
            std::vector<const att_callback_event*> copies{};
            for(const auto& event : failure.callbacks)
                if(event.call == packet_callback::copy) copies.push_back(&event);
            if(copies.empty()) continue;

            const auto success = generate_att_packet_streams(
                agent, failure_case.parameters, deterministic_address_base);
            const std::vector<const std::vector<uint8_t>*> streams = {&success.start,
                                                                      &success.stop};
            ASSERT_LE(copies.size(), streams.size());
            for(size_t index = 0; index < copies.size(); ++index)
                EXPECT_EQ(copies.at(index)->bytes, *streams.at(index));
            ++compared;
        }
        EXPECT_GT(compared, 0u);
    }
}

}  // namespace
