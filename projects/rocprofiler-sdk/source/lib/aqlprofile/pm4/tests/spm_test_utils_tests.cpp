// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Self-tests for the SPM test helpers in spm_test_utils.hpp.

#include "spm_test_utils.hpp"

#include "lib/aqlprofile/core/amd_aql_pm4_ib_packet.h"
#include "lib/aqlprofile/core/spm_common.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <stdexcept>
#include <vector>

namespace spm_test_utils_tests
{
using namespace spm_test;

// PM4 type-3 header for an opcode followed by `payload` dwords.
uint32_t
pkt3(uint32_t opcode, uint32_t payload)
{
    return (3u << 30) | (((payload - 1) & 0x3FFF) << 16) | ((opcode & 0xFF) << 8);
}

TEST(SpmTestUtilsPm4, SetUconfigRegWritesConsecutiveRegisters)
{
    const std::vector<uint32_t> s = {pkt3(0x79, 3), 0x200, 0xAAAA, 0xBBBB};
    const auto                  e = parse_pm4(s.data(), s.size());
    ASSERT_EQ(e.size(), 2u);
    EXPECT_EQ(e[0].kind, Pm4Kind::set_uconfig_reg);
    EXPECT_EQ(e[0].reg, 0x200u);
    EXPECT_EQ(e[0].value, 0xAAAAu);
    EXPECT_EQ(e[1].reg, 0x201u);
    EXPECT_EQ(e[1].value, 0xBBBBu);
}

TEST(SpmTestUtilsPm4, SetShRegIgnoresIndexBits)
{
    const std::vector<uint32_t> s = {pkt3(0x76, 2), (1u << 28) | 0x40, 0x1};
    const auto                  e = parse_pm4(s.data(), s.size());
    ASSERT_EQ(e.size(), 1u);
    EXPECT_EQ(e[0].kind, Pm4Kind::set_sh_reg);
    EXPECT_EQ(e[0].reg, 0x40u);
}

TEST(SpmTestUtilsPm4, WriteDataWithoutIncrementTargetsOneRegister)
{
    // dst_sel = register (0), addr_incr = do not increment (1)
    const std::vector<uint32_t> s = {pkt3(0x37, 6), 1u << 16, 0x3456, 0, 0x11, 0x22, 0x33};
    const auto                  e = parse_pm4(s.data(), s.size());
    ASSERT_EQ(e.size(), 3u);
    for(const auto& x : e)
    {
        EXPECT_EQ(x.kind, Pm4Kind::write_data_reg);
        EXPECT_EQ(x.reg, 0x3456u);
    }
    EXPECT_EQ(e[2].value, 0x33u);

    const auto payloads = write_data_payloads(e);
    ASSERT_EQ(payloads.size(), 1u);
    EXPECT_EQ(payloads[0], (std::vector<uint32_t>{0x11, 0x22, 0x33}));
}

TEST(SpmTestUtilsPm4, CopyDataImmediateIsARegisterWrite)
{
    // src_sel = immediate (5), dst_sel = perfcounters (4)
    const std::vector<uint32_t> s = {pkt3(0x40, 5), 5u | (4u << 8), 0xCAFE, 0, 0x7000, 0x10};
    const auto                  e = parse_pm4(s.data(), s.size());
    ASSERT_EQ(e.size(), 1u);
    EXPECT_EQ(e[0].kind, Pm4Kind::copy_data_imm);
    EXPECT_EQ(e[0].reg, 0x7000u);
    EXPECT_EQ(e[0].value, 0xCAFEu);
    EXPECT_EQ(e[0].aux, 4u);
    EXPECT_EQ(e[0].extra, 0x10u);
}

TEST(SpmTestUtilsPm4, BarriersAndEventsAreMarkers)
{
    const std::vector<uint32_t> s = {pkt3(0x46, 1), 0x7, pkt3(0x10, 1), 0};
    const auto                  e = parse_pm4(s.data(), s.size());
    ASSERT_EQ(e.size(), 2u);
    EXPECT_EQ(e[0].kind, Pm4Kind::marker);
    EXPECT_EQ(e[1].kind, Pm4Kind::marker);
    EXPECT_EQ(e[1].packet, 1u);
}

TEST(SpmTestUtilsPm4, SingleDwordNopIsHeaderOnly)
{
    // count field 0x3FFF: what the builders emit for BuildNopPacket(cmd, 1)
    const std::vector<uint32_t> s = {pkt3(0x10, 0), pkt3(0x79, 2), 0x10, 0x99};
    const auto                  e = parse_pm4(s.data(), s.size());
    ASSERT_EQ(e.size(), 2u);
    EXPECT_EQ(e[0].kind, Pm4Kind::marker);
    EXPECT_EQ(e[1].kind, Pm4Kind::set_uconfig_reg);
    EXPECT_EQ(e[1].packet, 1u);
}

TEST(SpmTestUtilsPm4, RejectsMalformedStreams)
{
    const std::vector<uint32_t> unknown   = {pkt3(0x99, 1), 0};
    const std::vector<uint32_t> truncated = {pkt3(0x79, 3), 0x200, 0x1};
    const std::vector<uint32_t> type0     = {0x00001234, 0};
    EXPECT_THROW(parse_pm4(unknown.data(), unknown.size()), std::runtime_error);
    EXPECT_THROW(parse_pm4(truncated.data(), truncated.size()), std::runtime_error);
    EXPECT_THROW(parse_pm4(type0.data(), type0.size()), std::runtime_error);
}

TEST(SpmTestUtilsPm4, FollowsIndirectBufferOfAqlPacket)
{
    alignas(4) static const uint32_t ib[] = {pkt3(0x79, 2), 0x10, 0x99};
    const auto                       addr = reinterpret_cast<uintptr_t>(ib);

    amd_aql_pm4_ib_packet_t pkt{};
    pkt.pm4_ib_format     = AMD_AQL_PM4_IB_FORMAT;
    pkt.pm4_ib_command[0] = pkt3(0x3F, 3);
    pkt.pm4_ib_command[1] = static_cast<uint32_t>(addr) & ~0x3u;
    pkt.pm4_ib_command[2] = static_cast<uint32_t>(uint64_t{addr} >> 32);
    pkt.pm4_ib_command[3] = (1u << 23) | 3u;  // valid, 3 dwords

    const auto e = parse_aql_pm4_ib(&pkt);
    ASSERT_EQ(e.size(), 1u);
    EXPECT_EQ(e[0].reg, 0x10u);
    EXPECT_EQ(e[0].value, 0x99u);
}

// A hand-made descriptor covering a global 16-bit counter, a per-SE 32-bit counter and a per-SE
// counter expanded over 2 SAs x 2 WGPs. Checks that the slot enumeration and encoder agree with
// the public decoder, independently of any command builder.
class SpmTestUtilsLayout : public ::testing::Test
{
protected:
    void SetUp() override
    {
        page_.assign(SPM_DESC_SIZE, 0);
        auto* d            = reinterpret_cast<SpmBufferDesc*>(page_.data());
        d->version         = 1;
        d->global_num_line = 2;
        d->se_num_line     = 2;
        d->num_se          = 2;
        d->num_sa          = 2;
        d->num_wgp         = 2;
        d->num_xcc         = 1;
        d->num_events      = 3;
        uint16_t* map      = d->get_counter_map();
        map[0]             = 4 | SPM_COUNTER_MAP_GLOBAL_FLAG;  // global, 16-bit
        map[1]             = 0 | SPM_COUNTER_MAP_32BIT_FLAG;   // per SE, 32-bit
        map[2]             = 1 | SPM_COUNTER_MAP_SA_FLAG | SPM_COUNTER_MAP_WGP_FLAG;  // per SA/WGP
        map[3]             = 2;  // (sa 0, wgp 1)
        map[4]             = 3;  // (sa 1, wgp 0)
        map[5]             = 4;  // (sa 1, wgp 1)
        desc_.data         = page_.data();
        desc_.size         = page_.size();
    }

    std::vector<char>            page_;
    aqlprofile_spm_buffer_desc_t desc_{};
};

TEST_F(SpmTestUtilsLayout, EnumeratesSlotsInDecoderOrder)
{
    const auto layout = read_layout(desc_);
    EXPECT_EQ(layout.segment_words, (2u + 2u * 2u) * 16u);
    ASSERT_EQ(layout.counter_map.size(), 6u);

    const auto slots = enumerate_slots(layout);
    // 1 global + 2 SEs x 1 (32-bit) + 2 SEs x 4 positions (SA/WGP)
    ASSERT_EQ(slots.size(), 1u + 2u + 8u);
    EXPECT_EQ(slots[0].shader_engine, -1);
    EXPECT_EQ(slots[0].lo_word, 4u);
    EXPECT_TRUE(slots[1].is_32bit);
    EXPECT_EQ(slots[1].lo_word, 32u);                  // se_base = 2 lines * 16
    EXPECT_EQ(slots[2].lo_word, 32u + 32u);            // + se_step for SE 1
    EXPECT_EQ(slots[4].shader_engine, (1 << 24) | 0);  // SE 0, SA 0, WGP 1
    EXPECT_TRUE(check_slot_layout(layout, slots).empty());
}

TEST_F(SpmTestUtilsLayout, EncodedSamplesDecodeToTheSameValues)
{
    const auto layout = read_layout(desc_);
    const auto slots  = enumerate_slots(layout);

    std::vector<uint64_t>              ts     = {0x1111222233334444ull, 0x1111222233335555ull};
    std::vector<std::vector<uint64_t>> values = {{}, {}};
    std::vector<DecodedValue>          expected;
    for(size_t s = 0; s < ts.size(); ++s)
        for(size_t k = 0; k < slots.size(); ++k)
        {
            const uint64_t v = slots[k].is_32bit ? 0x00010000ull * (k + 1) + s : 100 * k + s;
            values[s].push_back(v);
            expected.push_back({ts[s], v, slots[k].event, slots[k].shader_engine});
        }

    const auto                words = encode_samples(layout, slots, ts, values);
    std::vector<DecodedValue> got;
    ASSERT_EQ(decode_samples(desc_, words, got), HSA_STATUS_SUCCESS);
    EXPECT_EQ(got, expected);
}

TEST_F(SpmTestUtilsLayout, AllOnesDecodesAsNoSample)
{
    const auto                         layout = read_layout(desc_);
    const auto                         slots  = enumerate_slots(layout);
    std::vector<std::vector<uint64_t>> values(1, std::vector<uint64_t>(slots.size(), 7));
    values[0][0] = 0xFFFF;      // 16-bit global
    values[0][1] = 0xFFFFFFFF;  // 32-bit per-SE

    const auto                words = encode_samples(layout, slots, {42}, values);
    std::vector<DecodedValue> got;
    ASSERT_EQ(decode_samples(desc_, words, got), HSA_STATUS_SUCCESS);
    ASSERT_EQ(got.size(), slots.size());
    EXPECT_EQ(got[0].value, UINT64_MAX);
    EXPECT_EQ(got[1].value, UINT64_MAX);
    EXPECT_EQ(got[2].value, 7u);
}

TEST_F(SpmTestUtilsLayout, DetectsOverlappingSlots)
{
    auto* map         = reinterpret_cast<SpmBufferDesc*>(page_.data())->get_counter_map();
    map[3]            = 1;  // expansion now shares word 1 with the base SA/WGP position
    const auto layout = read_layout(desc_);
    EXPECT_FALSE(check_slot_layout(layout, enumerate_slots(layout)).empty());
}

TEST_F(SpmTestUtilsLayout, DetectsTimestampOverlap)
{
    auto* map         = reinterpret_cast<SpmBufferDesc*>(page_.data())->get_counter_map();
    map[0]            = 2 | SPM_COUNTER_MAP_GLOBAL_FLAG;  // global word 2 is part of the timestamp
    const auto layout = read_layout(desc_);
    EXPECT_FALSE(check_slot_layout(layout, enumerate_slots(layout)).empty());
}
}  // namespace spm_test_utils_tests
