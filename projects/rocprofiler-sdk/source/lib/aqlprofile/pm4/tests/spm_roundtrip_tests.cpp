// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Builder/decoder round trip for SPM on existing architectures, without a GPU:
// aqlprofile_spm_create_packets -> descriptor layout and muxsel upload checks -> synthetic
// samples -> aqlprofile_spm_decode_stream_v1.

#include <gtest/gtest.h>

#include "spm_test_cases.hpp"
#include "spm_test_utils.hpp"

#include <functional>
#include <random>
#include <string>
#include <vector>

namespace spm_roundtrip_tests
{
using namespace spm_test;

constexpr size_t num_samples = 8;

std::string
join(const std::vector<std::string>& lines)
{
    std::string out;
    for(const auto& l : lines)
        out += "\n  " + l;
    return out;
}

class SpmRoundTripTest : public ::testing::TestWithParam<SpmCase>
{
protected:
    void SetUp() override
    {
        const auto& c = GetParam();
        set_          = create_spm_packets(register_agent(c.topology), c.events, c.interval);
        ASSERT_EQ(set_->status, HSA_STATUS_SUCCESS) << c.name;
        layout_ = read_layout(set_->desc);
        slots_  = enumerate_slots(layout_);
    }

    ScopedEnv                     agent_check_override_{"AQLPROFILE_SPM_OVERRIDE_AGENT_CHECK", "1"};
    std::unique_ptr<SpmPacketSet> set_;
    SpmLayout                     layout_;
    std::vector<SpmSlot>          slots_;
};

// Every value has its own position inside the sample, clear of the timestamp, including the
// high half of 32-bit values.
TEST_P(SpmRoundTripTest, SampleLayoutIsConsistent)
{
    EXPECT_EQ(layout_.num_events, GetParam().events.size());
    EXPECT_FALSE(slots_.empty());
    const auto problems = check_slot_layout(layout_, slots_);
    EXPECT_TRUE(problems.empty()) << "layout problems:" << join(problems);
}

// The muxsel tables uploaded by the START stream select a counter at every position the
// counter map points to (both halves for 32-bit values), and the timestamp at words 0..3.
TEST_P(SpmRoundTripTest, MuxselUploadMatchesCounterMap)
{
    const auto entries  = parse_aql_pm4_ib(&set_->packets.start_packet);
    const auto payloads = write_data_payloads(entries);
    ASSERT_EQ(payloads.size(), 2u) << "expected global and SE muxsel uploads";
    const auto& global = payloads[0];
    const auto& se     = payloads[1];

    auto entry = [](const std::vector<uint32_t>& table, size_t i) -> uint32_t {
        if(i / 2 >= table.size()) return 0xFFFF;
        return (table[i / 2] >> (16 * (i % 2))) & 0xFFFF;
    };

    for(size_t w = 0; w < 4; ++w)
        EXPECT_NE(entry(global, w), 0xFFFFu) << "timestamp word " << w << " not selected";

    const size_t se_base = size_t{layout_.global_lines} * 16;
    const size_t se_step = size_t{layout_.se_lines} * 16;
    for(size_t k = 0; k < slots_.size(); ++k)
    {
        const auto&    s         = slots_[k];
        const bool     is_global = s.shader_engine < 0;
        const auto&    table     = is_global ? global : se;
        const uint32_t se_index  = static_cast<uint32_t>(s.shader_engine) & 0xFFFF;
        const size_t   index     = is_global ? s.lo_word : s.lo_word - se_base - se_step * se_index;
        EXPECT_NE(entry(table, index), 0xFFFFu)
            << "slot " << k << " (event " << s.event << ") has no muxsel entry at " << index;
        if(s.is_32bit)
            EXPECT_NE(entry(table, index + 16), 0xFFFFu)
                << "slot " << k << " (event " << s.event << ") high half has no muxsel entry";
    }
}

// Writes random values into every slot of a few samples, runs them through the real
// aqlprofile decoder and expects every value back, with the right event and shader engine,
// in slot order.
TEST_P(SpmRoundTripTest, EncodedSamplesDecodeToTheSameValues)
{
    std::mt19937_64 rng{std::hash<std::string>{}(GetParam().name)};

    std::vector<uint64_t>              timestamps;
    std::vector<std::vector<uint64_t>> values(num_samples);
    std::vector<DecodedValue>          expected;
    for(size_t s = 0; s < num_samples; ++s)
    {
        timestamps.push_back(0x0001000000000000ull + 1216 * s);
        for(size_t k = 0; k < slots_.size(); ++k)
        {
            // stay below the all-ones "no sample" value
            const uint64_t limit = slots_[k].is_32bit ? 0xFFFFFFFFull : 0xFFFFull;
            const uint64_t v     = rng() % limit;
            values[s].push_back(v);
            expected.push_back({timestamps[s], v, slots_[k].event, slots_[k].shader_engine});
        }
    }

    const auto                words = encode_samples(layout_, slots_, timestamps, values);
    std::vector<DecodedValue> got;
    ASSERT_EQ(decode_samples(set_->desc, words, got), HSA_STATUS_SUCCESS);
    ASSERT_EQ(got.size(), slots_.size() * num_samples);
    for(size_t i = 0; i < got.size(); ++i)
    {
        ASSERT_TRUE(got[i] == expected[i])
            << "entry " << i << ": got event " << got[i].event << " se " << got[i].shader_engine
            << " value " << got[i].value << ", expected event " << expected[i].event << " se "
            << expected[i].shader_engine << " value " << expected[i].value;
    }
}

// A buffer that ends partway through a sample must be rejected rather than decoded.
TEST_P(SpmRoundTripTest, TruncatedChunkIsRejected)
{
    std::vector<std::vector<uint64_t>> values(1, std::vector<uint64_t>(slots_.size(), 1));
    auto                               words = encode_samples(layout_, slots_, {1}, values);
    words.pop_back();
    std::vector<DecodedValue> got;
    EXPECT_EQ(decode_samples(set_->desc, words, got), HSA_STATUS_ERROR_INVALID_ARGUMENT);
}

INSTANTIATE_TEST_SUITE_P(ExistingArchitectures,
                         SpmRoundTripTest,
                         ::testing::ValuesIn(existing_arch_cases()),
                         case_name);

// gfx9 SQ counters are 32-bit and take two of the 16 SPM slots: 8 fit, a 9th is rejected with an
// error status from packet creation rather than a crash.
TEST(SpmSlotLimits, Gfx942SqAcceptsEightCountersAndRejectsNine)
{
    ScopedEnv agent_check_override{"AQLPROFILE_SPM_OVERRIDE_AGENT_CHECK", "1"};

    std::vector<aqlprofile_pmc_event_t> events;
    for(uint32_t id = 4; id < 12; ++id)
        events.push_back(make_event(HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ, id));
    auto eight = create_spm_packets(register_agent(gfx942_topology), events, 1216);
    EXPECT_EQ(eight->status, HSA_STATUS_SUCCESS);

    events.push_back(make_event(HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ, 12));
    auto nine = create_spm_packets(register_agent(gfx942_topology), events, 1216);
    EXPECT_NE(nine->status, HSA_STATUS_SUCCESS);
}
}  // namespace spm_roundtrip_tests
